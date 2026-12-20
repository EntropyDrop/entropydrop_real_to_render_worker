"""Test production dispatch on an isolated, socket-only Redis, with fake I/O."""
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from redis.client import Pipeline
from redis.exceptions import ConnectionError
from rq import Queue
from rq.job import JobStatus
from rq.suspension import WORKERS_SUSPENDED
from rq.worker import WorkerStatus

import tasks
import task_group
from test_task_group_integration import redis_conn, redis_server, _enqueue_stage1  # noqa: F401
from test_inline_uv import pipeline, claim_type, MODEL, PIPELINE  # noqa: F401

# Other RQ versions always run via RecoveringWorker.
if pytest.importorskip("rq").__version__ != "2.10.0":
    pytest.skip("Requires pinned inline deployment", allow_module_level=True)
from batched_worker import BatchedWorker

_REAL_CONNECTION = tasks.redis_connection


def make(r, lane="0", ready=lambda: True):
    queues = [Queue(prefix+"queue_real_to_render", connection=r) for prefix in ("high_", "")]
    return BatchedWorker(queues, name="test-slot-"+lane, connection=r,
                         group_lease_key="slot:"+lane, inline_ready=ready,
                         orphan_grace_seconds=75, group_gate_poll_interval=0.01,
                         log_job_description=False)


def submit(w, ident="example"):
    return w.queues[1].enqueue(
        "tasks.submit_real_to_render",
        args=("example", False, "original.png", "image/png", "", MODEL, PIPELINE),
        job_id=ident, job_timeout=60, result_ttl=60,
    )


def test_no_early_claim(redis_conn):
    r = redis_conn
    w = make(r)
    assert w._take() is None
    job = _enqueue_stage1(r, "first")
    assert make(r, ready=lambda: False)._take() is None
    for block in (w.group_lease_key, WORKERS_SUSPENDED):
        r.set(block, "other")
        assert w._take() is None
        assert r.get(block) == b"other"
        r.delete(block)
    w._stop_requested = True
    assert w._take() is None
    w._stop_requested = False
    assert w.queues[1].job_ids == [job.id]
    urgent = _enqueue_stage1(r, "second", high=True)
    chosen, q = w._take()
    assert q.name.startswith("high_") and chosen.id == urgent.id
    assert w.queues[1].job_ids == [job.id]
    assert r.hget(w.key, "current_job") == chosen.id.encode()
    assert w.get_state() == WorkerStatus.BUSY
    assert chosen.get_status() == JobStatus.STARTED
    assert len(chosen.get_executions()) == 1 and chosen.timeout == 3600
    assert r.ttl(w.group_lease_key) > 0
    assert make(r)._take() is None
    r.set(w.group_lease_key, "another-owner")
    w.set_state(WorkerStatus.IDLE)
    assert r.get(w.group_lease_key) == b"another-owner"


@pytest.mark.parametrize("fault", ["before", "after", "race", "suspend", "cancel"])
def test_ambiguous_exec(redis_conn, monkeypatch, fault):
    r = redis_conn
    w = make(r)
    j = _enqueue_stage1(r, "one")
    other = _enqueue_stage1(r, "two")
    real = Pipeline.execute
    hit = []

    def inject(p, *args, **kw):
        if not hit and any(c[0][0] == "LPOP" for c in p.command_stack):
            hit.append(True)
            if fault == "before":
                p.reset()
                raise ConnectionError("disconnected before EXEC")
            if fault == "after":
                real(p, *args, **kw)
                raise ConnectionError("lost EXEC reply")
            if fault == "race":
                hit.append(_enqueue_stage1(r, "pro", high=True))
            if fault == "suspend":
                r.set(WORKERS_SUSPENDED, 1)
            if fault == "cancel":
                j.cancel()
        return real(p, *args, **kw)

    monkeypatch.setattr(Pipeline, "execute", inject)
    pair = w._take()
    assert hit
    assert other.get_status() == JobStatus.QUEUED
    if fault == "after":
        assert pair[0].id == j.id and w.queues[1].job_ids == [other.id]
        assert len(j.get_executions()) == 1 and r.get(w.group_lease_key)
        return
    assert pair is None and not r.get(w.group_lease_key)
    assert not j.get_executions()
    assert w.get_state() != WorkerStatus.BUSY
    assert w.queues[1].job_ids == ([other.id] if fault == "cancel" else [j.id, other.id])
    if fault == "race":
        assert w._take()[0].id == hit[1].id


def test_concurrent_dispatch(redis_conn):
    r = redis_conn
    first = _enqueue_stage1(r, "one")
    last = _enqueue_stage1(r, "two")
    barrier = threading.Barrier(2, timeout=3)
    workers = [make(r, str(i), lambda: barrier.wait() is not None) for i in range(2)]
    with ThreadPoolExecutor(2) as pool:
        result = list(pool.map(lambda w: w._take(), workers))
    assert sum(bool(k) for k in result) == 1
    assert len(first.get_executions()) == 1 and not last.get_executions()
    spare = workers[result.index(None)]
    spare.inline_ready = lambda: True
    assert spare._take()[0].id == last.id
    assert sum(bool(r.get(w.group_lease_key)) for w in workers) == 2


@pytest.mark.parametrize("fault", ["", "cancel-before", "cancel-read", "lease-lost", "once", "upload"])
def test_inline_transaction(pipeline, monkeypatch, fault):
    run, r = pipeline, pipeline.db
    w = make(r)
    run.fault = fault
    submit(w)
    if fault == "cancel-before":
        r.set(task_group.generation_cancellation_key("example"), 1)
    if fault in ("cancel-read", "lease-lost"):
        store = tasks.object_storage()
        download = store.download

        def modified(*a, **kw):
            result = download(*a, **kw)
            if fault == "lease-lost":
                r.set(task_group.stage_task_lock_key("example"), "someone-else")
            else:
                r.set(task_group.generation_cancellation_key("example"), 1)
            return result
        store.download = modified
        monkeypatch.setattr(tasks, "object_storage", lambda: store)
    job, q = w._take()
    transitions = []
    normal = tasks._fresh_transition

    def transition(*a):
        assert _REAL_CONNECTION() is r
        v = normal(*a)
        transitions.append(v)
        return v
    monkeypatch.setattr(tasks, "_fresh_transition", transition)
    job.perform()
    assert transitions
    if fault.startswith("cancel") or fault == "lease-lost":
        assert not run.submitted and not run.writes
        assert run.source_reads == int(fault != "cancel-before")
        if fault == "lease-lost":
            assert r.get(task_group.stage_task_lock_key("example")) == b"someone-else"
        return
    assert transitions == [1, 1]
    assert task_group.get_render_to_uv_done(r, "example") == "success"
    assert [m["status"] for m in run.messages()].count("success") == 1
    assert sum(m.get("provider_submission_state") == "in_flight" for m in run.messages()) == 1
    assert tasks.load_state("example")["provider_slot"] == "0"
    job.perform()
    assert len(run.submitted) == run.source_reads == 1
    assert [m["status"] for m in run.messages()].count("success") == 1


@pytest.mark.skipif(not hasattr(os, "fork"), reason="uses RQ's real fork supervisor")
def test_real_supervisor(pipeline, monkeypatch):
    r = pipeline.db
    w = make(r)
    first = submit(w)
    second = submit(w, "same-receipt")
    # Real Redis, real RQ fork, fake model and object storage. Any attempt
    # to create an out-of-band Redis connection in the horse fails.
    monkeypatch.setattr(tasks, "redis_connection", _REAL_CONNECTION)
    monkeypatch.setattr(tasks, "_standalone_redis", lambda: pytest.fail("extra Redis client"))
    assert w.work(burst=True, max_jobs=2, with_scheduler=False)
    assert first.get_status() == second.get_status() == JobStatus.FINISHED
    assert task_group.get_render_to_uv_done(r, "example") == "success"
    assert [m["status"] for m in pipeline.messages()].count("success") == 1
    assert not first.get_executions() and not second.get_executions()
    assert not r.get(w.group_lease_key)
    assert int(r.hget(w.key, "successful_job_count")) == 2


def test_fallback_recovers_dead_owner_and_leaves_live_owner(redis_conn):
    r = redis_conn
    w = make(r)
    first = _enqueue_stage1(r, "dead")
    _enqueue_stage1(r, "tail")
    w._take()
    other = make(r, "other")
    assert other.recover_interrupted_jobs() == 0
    assert first.get_status() == JobStatus.STARTED
    r.hset(w.key, "death", "1")
    assert w.recover_interrupted_jobs() == 1
    assert w.queues[1].job_ids[0] == first.id
    assert first.get_status() == JobStatus.QUEUED
    assert not first.get_executions() and not r.get(w.group_lease_key)
    assert other.recover_interrupted_jobs() == 0


def test_registry_cleanup_and_native_fallback(redis_conn):
    r = redis_conn
    w = make(r)
    for q in w.queues:
        for key in [q.failed_job_registry.key, q.finished_job_registry.key]:
            r.zadd(key, {"old": 1, "new": time.time()+300})
    r.set(w.queues[1].registry_cleaning_key, "other")
    w.clean_registries()
    assert r.zcard(w.queues[0].finished_job_registry.key) == 1
    assert r.zcard(w.queues[1].finished_job_registry.key) == 2
    r.delete(w.queues[1].registry_cleaning_key)
    reg = "rq:workers:"+w.queues[1].name
    r.sadd(reg, "rq:worker:missing")
    w.clean_registries()
    assert not r.sismember(reg, "rq:worker:missing")
    for q in w.queues:
        for key in [q.failed_job_registry.key, q.finished_job_registry.key]:
            assert r.zrange(key, 0, -1) == [b"new"]


def test_existing_receipt_never_reruns(pipeline):
    r = pipeline.db
    pipeline.go()
    w = make(r)
    submit(w)
    w._take()[0].perform()
    assert len(pipeline.submitted) == pipeline.source_reads == pipeline.calls == 1
    assert [m["status"] for m in pipeline.messages()].count("success") == 1


def test_pending_uv_recovery_does_not_resubmit(pipeline):
    r = pipeline.db
    pipeline.fault = "dead"
    pipeline.go()
    assert not task_group.get_render_to_uv_done(r, "example")
    r.delete(task_group.stage_task_lock_key("example"))
    pipeline.fault = ""
    w = make(r)
    submit(w)
    w._take()[0].perform()
    assert len(pipeline.submitted) == pipeline.source_reads == 1
    assert pipeline.calls == 2
    assert [m["status"] for m in pipeline.messages()].count("success") == 1


def test_lost_submit_reply_does_not_emit_status_twice(pipeline, monkeypatch):
    run = pipeline
    w = make(run.db)
    submit(w)
    transition = tasks._fresh_transition

    def retry_transition(*args):
        value = transition(*args)
        if args[1] == tasks._MARK_SUBMIT:
            assert value == transition(*args) == 1
        return value
    monkeypatch.setattr(tasks, "_fresh_transition", retry_transition)
    w._take()[0].perform()
    assert sum(m.get("provider_submission_state") == "in_flight" for m in run.messages()) == 1
    assert len(run.submitted) == run.calls == 1


def test_transient_read_failure_never_pops_extra_job(redis_conn, monkeypatch):
    r = redis_conn
    w = make(r)
    first = _enqueue_stage1(r, "first")
    second = _enqueue_stage1(r, "second")
    take = w._take
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("disconnected before read")
        return take()
    monkeypatch.setattr(w, "_take", flaky)
    assert w.dequeue_job_and_maintain_ttl(10, max_idle_time=2)[0].id == first.id
    assert w.queues[1].job_ids == [second.id]
    assert len(calls) == 2


def test_missing_commit_witness_stops_worker(redis_conn, monkeypatch):
    r = redis_conn
    w = make(r)
    job = _enqueue_stage1(r, "unknown")
    other = _enqueue_stage1(r, "next")
    real = Pipeline.execute
    lookup = r.get

    def disconnect(p, *a, **kw):
        if any(c[0][0] == "LPOP" for c in p.command_stack):
            real(p, *a, **kw)
            raise ConnectionError("lost EXEC reply")
        return real(p, *a, **kw)

    def deny(k, *a, **kw):
        if k == w.group_lease_key:
            raise ConnectionError("unavailable")
        return lookup(k, *a, **kw)
    monkeypatch.setattr(Pipeline, "execute", disconnect)
    monkeypatch.setattr(r, "get", deny)
    with pytest.raises(ConnectionError):
        w.dequeue_job_and_maintain_ttl(10, max_idle_time=2)
    assert w.get_state() == WorkerStatus.BUSY
    assert w.queues[1].job_ids == [other.id]
    assert job.get_status() == JobStatus.STARTED


def test_two_consumers_under_contention(redis_conn):
    """The first 16 claims must be priority jobs, even with contention."""
    r = redis_conn
    n = 96
    workers = [make(r, str(i)) for i in range(2)]
    expected = [_enqueue_stage1(r, str(i), high=i < 16).id for i in range(n)]
    start = threading.Barrier(2, timeout=3)
    observed = []
    guard = threading.Lock()

    def consume(w):
        start.wait()
        deadline = time.monotonic()+15
        while time.monotonic() < deadline:
            pair = w._take()
            if not pair:
                if not any(q.count for q in w.queues):
                    return
                continue
            job, q = pair
            with guard:
                observed.append(job.id)
            with r.pipeline() as p:
                w.cleanup_execution(job, p)
                job.set_status(JobStatus.FINISHED, pipeline=p)
                p.execute()
            w.set_state(WorkerStatus.IDLE)
        pytest.fail("The consumers could not drain the private queue")

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(consume, workers))
    assert len(set(observed)) == len(observed) == n
    assert sorted(observed) == sorted(expected)
    # Compare persisted dispatch timestamps in case the threads were
    # scheduled out of order after EXEC.
    stamps = [r.hget("rq:job:"+job_id, "started_at") for job_id in expected]
    assert stamps == sorted(stamps)
    assert all(not r.get(w.group_lease_key) for w in workers)
    assert not any(r.zcard(q.started_job_registry.key) for q in workers[0].queues)


@pytest.mark.parametrize("mode,flag,version,inline", [
    ("inline_http", True, "2.10.0", True),
    ("inline_http", False, "2.10.0", False),
    ("inline_http", True, "2.9.0", False),
    ("queue", True, "2.10.0", False),
])
def test_feature_is_opt_in(monkeypatch, redis_conn, mode, flag, version, inline):
    from types import SimpleNamespace
    import rq
    import inline_uv
    import run_worker
    import recovery
    import sys
    captured = []
    cfg = SimpleNamespace(
        inline_uv=mode == "inline_http", batch_scheduling=flag,
        image_slot=0, redis_url="redis://unused", recovery_interval=15,
        maintenance_interval=300, orphan_grace=75, group_job_timeout=3600,
        stage2_queue_base="queue_render_to_uv", group_lease_key="slot:0",
        group_lease_ttl=120, group_gate_poll_interval=1,
    )
    monkeypatch.setattr(run_worker, "get_settings", lambda: cfg)
    monkeypatch.setattr(sys, "argv", ["run_worker.py"])
    monkeypatch.setattr(run_worker, "configure_job_logging", lambda: None)
    monkeypatch.setattr(run_worker, "routes", lambda: None)
    monkeypatch.setattr(rq, "__version__", version)
    monkeypatch.setattr(inline_uv.LocalUV, "from_environment",
                        lambda c: SimpleNamespace(ready=lambda: True))
    monkeypatch.setattr(run_worker.Redis, "from_url", lambda *a, **kw: redis_conn)
    monkeypatch.setattr(recovery.RecoveringWorker, "work",
                        lambda self, **kw: captured.append(type(self)))
    run_worker.main()
    assert captured == [BatchedWorker if inline else recovery.RecoveringWorker]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="uses POSIX fork")
def test_two_processes_drain_the_private_queues(redis_conn):
    r = redis_conn
    n = 96
    jobs = [_enqueue_stage1(r, str(i), high=i % 6 == 0) for i in range(n)]
    pids = []
    for lane in ("0", "1"):
        pid = os.fork()
        if pid:
            pids.append(pid)
            continue
        try:
            w = make(r, lane)
            r.incr("test:launched")
            deadline = time.monotonic()+15
            while time.monotonic() < deadline:
                if int(r.get("test:launched")) < 2:
                    time.sleep(.01)
                    continue
                pair = w._take()
                if pair is None:
                    if any(q.count for q in w.queues):
                        continue
                    os._exit(0)
                job, q = pair
                with r.pipeline() as p:
                    p.incr("test:slot:"+lane)
                    p.hincrby("test:counts", job.id, 1)
                    w.cleanup_execution(job, p)
                    job.set_status(JobStatus.FINISHED, pipeline=p)
                    p.execute()
                w.set_state(WorkerStatus.IDLE)
                time.sleep(.002)
        except BaseException:
            os._exit(1)
        os._exit(2)
    status = [os.waitpid(pid, 0)[1] for pid in pids]
    assert status == [0, 0]
    assert r.hgetall("test:counts") == {j.id.encode(): b"1" for j in jobs}
    assert all(int(r.get("test:slot:"+lane) or b"0") > 0 for lane in ("0", "1"))
    stamps = [r.hget(j.key, "started_at") for j in jobs]
    ordered = stamps[::6]+[v for i, v in enumerate(stamps) if i % 6]
    assert ordered == sorted(ordered)
    assert not r.exists("slot:0", "slot:1")
