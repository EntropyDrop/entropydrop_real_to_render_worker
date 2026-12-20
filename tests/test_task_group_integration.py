"""Real-Redis integration tests for Stage 1 + Stage 2 task-group queuing."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace

import pytest
from redis import ConnectionError, Redis
from rq import Queue, Retry, Worker
from rq.job import Job, JobStatus
from rq.utils import utcformat

import recovery
import task_group
import tasks
from test_tasks import MODEL_VERSION, PIPELINE_PAYLOAD, SucceededProvider

_REAL_STAGE_TASK_LOCK = tasks.stage_task_lock


@pytest.fixture(scope="module")
def redis_server():
    executable = shutil.which("redis-server")
    if not executable:
        pytest.skip("redis-server is required for task-group integration tests")
    with tempfile.TemporaryDirectory(prefix="tg-rq-", dir="/tmp") as directory:
        socket_path = str(Path(directory) / "redis.sock")
        process = subprocess.Popen(
            [
                executable,
                "--port",
                "0",
                "--unixsocket",
                socket_path,
                "--save",
                "",
                "--appendonly",
                "no",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        connection = Redis(unix_socket_path=socket_path)
        try:
            for _ in range(100):
                if process.poll() is not None:
                    pytest.fail(process.stdout.read().decode())
                try:
                    if connection.ping():
                        break
                except ConnectionError:
                    time.sleep(0.02)
            else:
                pytest.fail("Private Redis did not start")
            yield connection
        finally:
            connection.close()
            process.terminate()
            process.wait(timeout=5)
            process.stdout.close()


@pytest.fixture
def redis_conn(redis_server, monkeypatch):
    redis_server.flushdb()
    monkeypatch.setattr(tasks, "redis_connection", lambda: redis_server)
    return redis_server


def _enqueue_stage1(conn: Redis, log_id: str, high: bool = False, timeout: int = 60) -> Job:
    q_name = ("high_" if high else "") + "queue_real_to_render"
    queue = Queue(q_name, connection=conn)
    return queue.enqueue(
        "tasks.submit_real_to_render",
        args=(
            log_id,
            True,
            f"uploads/{log_id}.png",
            "image/png",
            "high_" if high else "",
            MODEL_VERSION,
            PIPELINE_PAYLOAD,
        ),
        job_id=f"generation_{log_id}_real_to_render",
        job_timeout=timeout,
    )


def _enqueue_stage2(conn: Redis, log_id: str, high: bool = False) -> Job:
    q_name = ("high_" if high else "") + "queue_render_to_uv"
    queue = Queue(q_name, connection=conn)
    return queue.enqueue(
        "worker_tasks.task_render_to_uv",
        args=(
            log_id,
            True,
            f"real_to_render_intermediate/{log_id}.png",
            "image/png",
            MODEL_VERSION,
            "SKING_DDJ_v66.pt",
            "mappings_256x512",
        ),
        job_id=f"generation_{log_id}_render_to_uv",
        job_timeout=600,
        retry=Retry(max=5, interval=[5, 15, 30, 60, 120]),
    )


def _make_worker(conn: Redis, name: str = "stage1-worker") -> recovery.RecoveringWorker:
    queues = [
        Queue("high_queue_real_to_render", connection=conn),
        Queue("queue_real_to_render", connection=conn),
    ]
    return recovery.RecoveringWorker(
        queues,
        name=name,
        connection=conn,
        orphan_grace_seconds=75,
        group_job_timeout=3600,
        stage2_queue_base="queue_render_to_uv",
        group_lease_key=task_group.DEFAULT_GROUP_LEASE_KEY,
        group_lease_ttl=60,
        group_gate_poll_interval=0.05,
    )


def test_stage2_backlog_blocks_stage1_dequeue_until_drained(redis_conn):
    _enqueue_stage1(redis_conn, "group-next")
    stage2_job = _enqueue_stage2(redis_conn, "backlog-uv")

    worker = _make_worker(redis_conn)
    assert task_group.stage2_has_pending_work(redis_conn) is True
    # Burst dequeue must refuse to pop Stage 1 while Stage 2 has queued work.
    assert worker.dequeue_job_and_maintain_ttl(timeout=None) is None
    assert redis_conn.llen("rq:queue:queue_real_to_render") == 1
    assert redis_conn.get(task_group.DEFAULT_GROUP_LEASE_KEY) is None

    # Simulate Stage 2 worker completing the backlog job.
    redis_conn.lpop("rq:queue:queue_render_to_uv")
    redis_conn.hset(stage2_job.key, "status", JobStatus.FINISHED.value)
    redis_conn.set(task_group.render_to_uv_done_key("backlog-uv"), "success", ex=60)

    assert task_group.stage2_has_pending_work(redis_conn) is False
    result = worker.dequeue_job_and_maintain_ttl(timeout=None)
    assert result is not None
    job, queue = result
    assert job.id == "generation_group-next_real_to_render"
    assert queue.name == "queue_real_to_render"
    assert redis_conn.get(task_group.DEFAULT_GROUP_LEASE_KEY) is not None
    worker._release_active_group_lease()
    assert redis_conn.get(task_group.DEFAULT_GROUP_LEASE_KEY) is None


def test_stage2_scheduled_retry_still_blocks_stage1(redis_conn):
    _enqueue_stage1(redis_conn, "waiting-stage1")
    uv_queue = Queue("queue_render_to_uv", connection=redis_conn)
    uv_queue.enqueue_in(
        timedelta(seconds=30),
        "worker_tasks.task_render_to_uv",
        args=("retrying-uv", True, "intermediate.png", "image/png", MODEL_VERSION, "p.pt", "m"),
        job_id="generation_retrying-uv_render_to_uv",
    )

    worker = _make_worker(redis_conn)
    assert task_group.stage2_has_pending_work(redis_conn) is True
    assert worker.dequeue_job_and_maintain_ttl(timeout=None) is None

    # Once the retrying job is cancelled by the user, Stage 1 is unblocked.
    redis_conn.set(task_group.generation_cancellation_key("retrying-uv"), "1", ex=60)
    assert task_group.stage2_has_pending_work(redis_conn) is False
    result = worker.dequeue_job_and_maintain_ttl(timeout=None)
    assert result is not None
    assert result[0].id == "generation_waiting-stage1_real_to_render"
    worker._release_active_group_lease()


def test_stale_stage2_worker_registration_does_not_deadlock_stage1(redis_conn):
    """Incomplete/dead GPU worker entries after tunnel drops must not block Stage 1."""
    stage2_job = _enqueue_stage2(redis_conn, "ghost-uv")
    redis_conn.lpop("rq:queue:queue_render_to_uv")
    redis_conn.hset(
        stage2_job.key,
        mapping={"status": JobStatus.STARTED.value, "worker_name": "dead-uv-worker"},
    )
    wip_key = Queue("queue_render_to_uv", connection=redis_conn).started_job_registry.key
    future_ts = time.time() + 300
    redis_conn.zadd(wip_key, {f"{stage2_job.id}:exec1": future_ts})

    # Live GPU worker with matching current_job MUST block Stage 1.
    worker_key = f"{Worker.redis_worker_namespace_prefix}dead-uv-worker"
    redis_conn.hset(
        worker_key,
        mapping={
            "current_job": stage2_job.id,
            "last_heartbeat": utcformat(datetime.now(timezone.utc)),
        },
    )
    assert task_group.stage2_has_pending_work(redis_conn) is True

    # Incomplete worker registration (missing current_job, as seen after tunnel drops)
    # MUST NOT block Stage 1.
    redis_conn.hdel(worker_key, "current_job")
    assert task_group.stage2_has_pending_work(redis_conn) is False

    # Worker marked dead MUST NOT block Stage 1.
    redis_conn.hset(
        worker_key,
        mapping={
            "current_job": stage2_job.id,
            "death": utcformat(datetime.now(timezone.utc)),
        },
    )
    assert task_group.stage2_has_pending_work(redis_conn) is False

    # Live worker registration with expired WIP score MUST NOT block Stage 1.
    redis_conn.hdel(worker_key, "death")
    redis_conn.zadd(wip_key, {f"{stage2_job.id}:exec1": time.time() - 5})
    assert task_group.stage2_has_pending_work(redis_conn) is False

    # Live worker registration when done marker is already set MUST NOT block Stage 1.
    redis_conn.zadd(wip_key, {f"{stage2_job.id}:exec1": time.time() + 300})
    redis_conn.set(task_group.render_to_uv_done_key("ghost-uv"), "success", ex=60)
    assert task_group.stage2_has_pending_work(redis_conn) is False


def test_active_group_lease_prevents_second_worker_from_dequeuing(redis_conn):
    _enqueue_stage1(redis_conn, "job-1")
    _enqueue_stage1(redis_conn, "job-2")

    worker1 = _make_worker(redis_conn, name="worker-1")
    worker2 = _make_worker(redis_conn, name="worker-2")

    first = worker1.dequeue_job_and_maintain_ttl(timeout=None)
    assert first is not None and first[0].id == "generation_job-1_real_to_render"

    # Second worker cannot dequeue job-2 while worker-1 holds the task-group lease.
    assert worker2.dequeue_job_and_maintain_ttl(timeout=None) is None
    assert redis_conn.llen("rq:queue:queue_real_to_render") == 1

    worker1._release_active_group_lease()
    second = worker2.dequeue_job_and_maintain_ttl(timeout=None)
    assert second is not None and second[0].id == "generation_job-2_real_to_render"
    worker2._release_active_group_lease()


def test_pro_priority_preempts_normal_queue_while_first_group_runs_stage2(redis_conn):
    """Because waiting tasks stay in Redis until Stage 2 finishes, Pro jumps next."""
    _enqueue_stage1(redis_conn, "free-1", high=False)
    _enqueue_stage1(redis_conn, "free-2", high=False)
    worker = _make_worker(redis_conn)

    # Worker dequeues free-1 and hands it off to Stage 2.
    first = worker.dequeue_job_and_maintain_ttl(timeout=None)
    assert first[0].id == "generation_free-1_real_to_render"
    uv_job = _enqueue_stage2(redis_conn, "free-1", high=False)

    # While free-1 is still in Stage 2, a Pro task arrives in high_queue_real_to_render.
    _enqueue_stage1(redis_conn, "pro-1", high=True)

    # Even if worker-1 released the lease early, Stage 2 still blocks dequeue!
    worker._release_active_group_lease()
    assert worker.dequeue_job_and_maintain_ttl(timeout=None) is None

    # Stage 2 finishes free-1 -> next dequeued group MUST be pro-1 ahead of free-2!
    redis_conn.lpop("rq:queue:queue_render_to_uv")
    redis_conn.hset(uv_job.key, "status", JobStatus.FINISHED.value)
    redis_conn.set(task_group.render_to_uv_done_key("free-1"), "success", ex=60)

    next_group = worker.dequeue_job_and_maintain_ttl(timeout=None)
    assert next_group is not None
    assert next_group[0].id == "generation_pro-1_real_to_render"
    worker._release_active_group_lease()

    third_group = worker.dequeue_job_and_maintain_ttl(timeout=None)
    assert third_group is not None
    assert third_group[0].id == "generation_free-2_real_to_render"
    worker._release_active_group_lease()


def test_wait_for_render_to_uv_waits_through_retry_until_done(redis_conn, monkeypatch):
    uv_job = _enqueue_stage2(redis_conn, "retry-uv-wait")
    monkeypatch.setattr(
        tasks,
        "get_settings",
        lambda: SimpleNamespace(
            stage2_wait_timeout=5,
            stage2_poll_interval=0.02,
            stage2_queue_base="queue_render_to_uv",
        ),
    )

    events = []

    def simulate_gpu_worker():
        time.sleep(0.05)
        # Transition: queued -> scheduled (transient retry) -> done:success
        redis_conn.lpop("rq:queue:queue_render_to_uv")
        redis_conn.hset(uv_job.key, "status", JobStatus.SCHEDULED.value)
        events.append("scheduled")
        time.sleep(0.08)
        redis_conn.hset(uv_job.key, "status", JobStatus.FINISHED.value)
        redis_conn.set(task_group.render_to_uv_done_key("retry-uv-wait"), "success", ex=60)
        events.append("finished")

    thread = threading.Thread(target=simulate_gpu_worker)
    thread.start()
    outcome = tasks.wait_for_render_to_uv("retry-uv-wait")
    thread.join(timeout=2)

    assert outcome == "done:success"
    assert events == ["scheduled", "finished"]


def test_wait_for_render_to_uv_cancels_queued_job_on_user_cancel(redis_conn, monkeypatch):
    uv_job = _enqueue_stage2(redis_conn, "cancel-uv-queued")
    redis_conn.set(task_group.generation_cancellation_key("cancel-uv-queued"), "1", ex=60)
    monkeypatch.setattr(
        tasks,
        "get_settings",
        lambda: SimpleNamespace(
            stage2_wait_timeout=5,
            stage2_poll_interval=0.02,
            stage2_queue_base="queue_render_to_uv",
        ),
    )

    outcome = tasks.wait_for_render_to_uv("cancel-uv-queued")
    assert outcome == "cancelled"
    assert Job.fetch(uv_job.id, connection=redis_conn).get_status() == JobStatus.CANCELED


def test_wait_for_render_to_uv_waits_for_live_gpu_inference_even_when_cancelled(
    redis_conn, monkeypatch
):
    """Avoid GPU contention: if Stage 2 is mid-GPU inference when cancelled, wait for exit."""
    uv_job = _enqueue_stage2(redis_conn, "cancel-uv-running")
    redis_conn.lpop("rq:queue:queue_render_to_uv")
    redis_conn.hset(
        uv_job.key,
        mapping={"status": JobStatus.STARTED.value, "worker_name": "live-gpu-worker"},
    )
    wip_key = Queue("queue_render_to_uv", connection=redis_conn).started_job_registry.key
    redis_conn.zadd(wip_key, {f"{uv_job.id}:exec-live": time.time() + 300})
    redis_conn.hset(
        f"{Worker.redis_worker_namespace_prefix}live-gpu-worker",
        mapping={"current_job": uv_job.id},
    )
    redis_conn.set(task_group.generation_cancellation_key("cancel-uv-running"), "1", ex=60)
    monkeypatch.setattr(
        tasks,
        "get_settings",
        lambda: SimpleNamespace(
            stage2_wait_timeout=5,
            stage2_poll_interval=0.02,
            stage2_queue_base="queue_render_to_uv",
        ),
    )

    gpu_exited = []

    def finish_cancelled_gpu():
        time.sleep(0.08)
        gpu_exited.append(True)
        redis_conn.set(
            task_group.render_to_uv_done_key("cancel-uv-running"), "cancelled", ex=60
        )

    thread = threading.Thread(target=finish_cancelled_gpu)
    thread.start()
    outcome = tasks.wait_for_render_to_uv("cancel-uv-running")
    thread.join(timeout=2)

    assert gpu_exited == [True]
    assert outcome == "done:cancelled"


def test_end_to_end_task_group_serialization_with_real_redis(redis_conn, monkeypatch):
    """Full end-to-end verification: Group 1 completes Stage 1+2 before Group 2 starts Stage 1."""
    timeline = []

    class TrackingProvider(SucceededProvider):
        def submit(self, **kwargs):
            timeline.append(("stage1_submit", kwargs["prompt"]))
            return f"prov-{len(timeline)}"

    monkeypatch.setattr(
        tasks,
        "get_settings",
        lambda: SimpleNamespace(
            result_queue_key="generate_results",
            state_ttl=3600,
            poll_interval=0,
            delayed_poll_interval=1,
            max_wait=320,
            hard_wait=1800,
            result_recovery_window=5400,
            recovery_retry_intervals=(1, 2, 3),
            job_timeout=320,
            group_job_timeout=3600,
            stage2_queue_base="queue_render_to_uv",
            stage2_wait_timeout=5,
            stage2_poll_interval=0.02,
            group_lease_ttl=60,
            render_to_uv_task="worker_tasks.task_render_to_uv",
            render_to_uv_job_timeout=600,
            render_to_uv_retry_max=5,
            render_to_uv_retry_intervals=(5, 15, 30, 60, 120),
        ),
    )
    monkeypatch.setattr(tasks, "provider_client", lambda model: TrackingProvider())
    monkeypatch.setattr(
        tasks,
        "object_storage",
        lambda: SimpleNamespace(
            download=lambda key, is_public: b"src",
            upload_png=lambda key, data, is_public: key,
        ),
    )
    monkeypatch.setattr(tasks, "image_data_url", lambda *args: "data:src")
    monkeypatch.setattr(tasks, "template_data_urls", lambda paths: [])
    monkeypatch.setattr(tasks, "load_stage1_assets", lambda pipeline: ("prompt", ()))
    monkeypatch.setattr(
        tasks, "normalize_combined_render", lambda raw: (b"norm", (512, 512))
    )
    monkeypatch.setattr(tasks, "validate_combined_render_shape", lambda png: 1.0)

    # Background simulated GPU UV worker consuming [high_]queue_render_to_uv.
    stop_uv = threading.Event()

    def uv_worker_loop():
        while not stop_uv.is_set():
            item = redis_conn.blpop(
                ["rq:queue:high_queue_render_to_uv", "rq:queue:queue_render_to_uv"],
                timeout=0.05,
            )
            if not item:
                continue
            _, raw_job_id = item
            job_id = raw_job_id.decode()
            job = Job.fetch(job_id, connection=redis_conn)
            log_id = job.args[0]
            timeline.append(("stage2_start", log_id))
            time.sleep(0.05)
            timeline.append(("stage2_done", log_id))
            redis_conn.hset(job.key, "status", JobStatus.FINISHED.value)
            redis_conn.set(task_group.render_to_uv_done_key(log_id), "success", ex=60)

    uv_thread = threading.Thread(target=uv_worker_loop)
    uv_thread.start()
    try:
        _enqueue_stage1(redis_conn, "group-a", high=False)
        _enqueue_stage1(redis_conn, "group-b", high=False)
        worker = _make_worker(redis_conn)

        for expected_id in ("group-a", "group-b"):
            pair = worker.dequeue_job_and_maintain_ttl(timeout=None)
            assert pair is not None
            job, _ = pair
            assert job.args[0] == expected_id
            assert recovery.enforce_group_job_timeout(job, 3600) is True
            assert job.timeout == 3600
            tasks.submit_real_to_render(*job.args)
            worker._release_active_group_lease()
    finally:
        stop_uv.set()
        uv_thread.join(timeout=2)

    assert timeline == [
        ("stage1_submit", "prompt"),
        ("stage2_start", "group-a"),
        ("stage2_done", "group-a"),
        ("stage1_submit", "prompt"),
        ("stage2_start", "group-b"),
        ("stage2_done", "group-b"),
    ]


def test_dead_worker_recovery_clears_group_lease(redis_conn):
    job = _enqueue_stage1(redis_conn, "crashed-group")
    redis_conn.lpop("rq:queue:queue_real_to_render")
    redis_conn.hset(
        job.key,
        mapping={"status": JobStatus.STARTED.value, "worker_name": "dead-r2r-worker"},
    )
    wip_key = Queue("queue_real_to_render", connection=redis_conn).started_job_registry.key
    redis_conn.zadd(wip_key, {f"{job.id}:exec-dead": time.time() + 300})
    redis_conn.set(
        task_group.DEFAULT_GROUP_LEASE_KEY,
        "dead-r2r-worker:token123",
        ex=120,
    )
    redis_conn.set(
        task_group.stage_task_lock_key("crashed-group"),
        "dead-r2r-worker:locktoken456",
        ex=380,
    )

    recovered = recovery.recover_interrupted_jobs(
        redis_conn,
        [Queue("queue_real_to_render", connection=redis_conn)],
        orphan_grace_seconds=75,
        group_lease_key=task_group.DEFAULT_GROUP_LEASE_KEY,
    )
    assert recovered == 1
    assert redis_conn.get(task_group.DEFAULT_GROUP_LEASE_KEY) is None
    assert redis_conn.get(task_group.stage_task_lock_key("crashed-group")) is None
    assert redis_conn.lrange("rq:queue:queue_real_to_render", 0, -1) == [job.id.encode()]


def test_dead_worker_recovery_does_not_clear_other_workers_task_lock(redis_conn):
    job = _enqueue_stage1(redis_conn, "other-lock-group")
    redis_conn.lpop("rq:queue:queue_real_to_render")
    redis_conn.hset(
        job.key,
        mapping={"status": JobStatus.STARTED.value, "worker_name": "dead-r2r-worker"},
    )
    wip_key = Queue("queue_real_to_render", connection=redis_conn).started_job_registry.key
    redis_conn.zadd(wip_key, {f"{job.id}:exec-dead": time.time() + 300})
    redis_conn.set(
        task_group.stage_task_lock_key("other-lock-group"),
        "live-other-worker:locktoken999",
        ex=380,
    )

    recovered = recovery.recover_interrupted_jobs(
        redis_conn,
        [Queue("queue_real_to_render", connection=redis_conn)],
        orphan_grace_seconds=75,
        group_lease_key=task_group.DEFAULT_GROUP_LEASE_KEY,
    )
    assert recovered == 1
    assert (
        redis_conn.get(task_group.stage_task_lock_key("other-lock-group"))
        == b"live-other-worker:locktoken999"
    )


def test_real_stage_task_lock_tags_worker_name_and_recovers_immediately(
    redis_conn, monkeypatch
):
    """A worker-tagged task lock left behind by a crash is cleared on recovery."""
    # Restore real stage_task_lock (conftest replaces it with an autouse mock).
    monkeypatch.setattr(tasks, "stage_task_lock", _REAL_STAGE_TASK_LOCK)
    monkeypatch.setattr(tasks, "redis_connection", lambda: redis_conn)
    monkeypatch.setattr(
        tasks,
        "get_settings",
        lambda: SimpleNamespace(job_timeout=320, group_lease_ttl=120),
    )
    fake_dead_job = SimpleNamespace(worker_name="dead-r2r-worker")
    monkeypatch.setattr(tasks, "get_current_job", lambda: fake_dead_job)

    # Acquire lock as dead-r2r-worker and simulate sudden process crash (no release).
    lock_key = task_group.stage_task_lock_key("crash-tag-1")
    token = tasks._stage_task_lock_token()
    assert token.startswith("dead-r2r-worker:")
    lock = redis_conn.lock(lock_key, timeout=380, blocking_timeout=0)
    assert lock.acquire(blocking=False, token=token) is True
    assert redis_conn.get(lock_key).decode().startswith("dead-r2r-worker:")

    # Recovery of the crashed job must release the dead worker's lock.
    job = _enqueue_stage1(redis_conn, "crash-tag-1")
    redis_conn.lpop("rq:queue:queue_real_to_render")
    redis_conn.hset(
        job.key,
        mapping={"status": JobStatus.STARTED.value, "worker_name": "dead-r2r-worker"},
    )
    wip_key = Queue("queue_real_to_render", connection=redis_conn).started_job_registry.key
    redis_conn.zadd(wip_key, {f"{job.id}:exec-crash": time.time() + 300})

    recovered = recovery.recover_interrupted_jobs(
        redis_conn,
        [Queue("queue_real_to_render", connection=redis_conn)],
        orphan_grace_seconds=75,
        group_lease_key=task_group.DEFAULT_GROUP_LEASE_KEY,
    )
    assert recovered == 1
    assert redis_conn.get(lock_key) is None

    # New worker immediately acquires stage_task_lock without contention.
    monkeypatch.setattr(
        tasks, "get_current_job", lambda: SimpleNamespace(worker_name="new-r2r-worker")
    )
    with tasks.stage_task_lock("crash-tag-1") as acquired:
        assert acquired is True
        assert redis_conn.get(lock_key).decode().startswith("new-r2r-worker:")
    assert redis_conn.get(lock_key) is None


def test_contended_lock_retry_requeues_at_front_in_rq_scheduler(
    redis_conn, monkeypatch
):
    """Even if a job hits a contended lock and returns Retry, RQScheduler puts it at queue front."""
    from contextlib import nullcontext
    from rq.scheduler import RQScheduler

    # Enqueue target job followed by two waiting jobs behind it.
    job_target = _enqueue_stage1(redis_conn, "retry-front")
    job_behind_1 = _enqueue_stage1(redis_conn, "behind-1")
    job_behind_2 = _enqueue_stage1(redis_conn, "behind-2")

    queue = Queue("queue_real_to_render", connection=redis_conn)
    worker = _make_worker(redis_conn, name="retry-worker")

    monkeypatch.setattr(tasks, "stage_task_lock", lambda log_id: nullcontext(False))
    monkeypatch.setattr(
        tasks,
        "get_settings",
        lambda: SimpleNamespace(job_timeout=320, group_lease_ttl=120),
    )

    dequeued = worker.dequeue_job_and_maintain_ttl(timeout=None)
    assert dequeued is not None
    job, dequeued_queue = dequeued
    assert job.id == job_target.id

    # Execute the job synchronously via RQ's perform_job (exact production retry path).
    worker.prepare_job_execution(job)
    worker.perform_job(job, dequeued_queue)
    worker._release_active_group_lease()

    # Verify front-of-queue retry flags were persisted onto the Redis job hash.
    assert redis_conn.hget(job.key, "enqueue_at_front") == b"1"
    assert redis_conn.hget(job.key, "enqueue_at_front_on_retry") == b"1"

    sched_key = queue.scheduled_job_registry.key
    if redis_conn.zscore(sched_key, job.id) is None:
        # Older RQ (<2.10) requeues immediately rather than scheduling; simulate
        # the scheduled retry path explicitly so scheduler ordering is always tested.
        redis_conn.lrem("rq:queue:queue_real_to_render", 0, job.id)
        redis_conn.zadd(sched_key, {job.id: time.time() - 1})
    else:
        # RQ 2.10+: fast-forward scheduled timestamp into the past.
        redis_conn.zadd(sched_key, {job.id: time.time() - 1})

    scheduler = RQScheduler([queue], connection=redis_conn)
    scheduler._scheduled_job_registries = [queue.scheduled_job_registry]
    scheduler.enqueue_scheduled_jobs()

    # The retried job MUST be back at index 0 (front), ahead of behind-1 and behind-2!
    assert redis_conn.lrange("rq:queue:queue_real_to_render", 0, -1) == [
        job_target.id.encode(),
        job_behind_1.id.encode(),
        job_behind_2.id.encode(),
    ]


def test_empty_gate_and_state_expiry_each_use_one_batch(redis_conn, monkeypatch):
    from redis.client import Pipeline

    batches = []
    original = Pipeline.execute

    def track(pipe, *args, **kwargs):
        batches.append((pipe.transaction, [cmd[0] for cmd, _ in pipe.command_stack]))
        return original(pipe, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "execute", track)
    monkeypatch.setattr(tasks, "get_settings", lambda: SimpleNamespace(state_ttl=120))
    assert not task_group.stage2_has_pending_work(redis_conn)
    tasks.save_state("batch", progress=25)
    assert batches == [
        (True, ["LRANGE", "LRANGE", "ZRANGE", "ZRANGE", "ZRANGE"] * 2),
        (True, ["HSET", "EXPIRE"]),
    ]
    assert 0 < redis_conn.ttl(tasks.state_key("batch")) <= 120


def test_uv_arrival_while_acquiring_lease_still_blocks_stage1(redis_conn, monkeypatch):
    _enqueue_stage1(redis_conn, "next")
    acquire = recovery.acquire_group_lease

    def acquire_and_enqueue(*args):
        result = acquire(*args)
        _enqueue_stage2(redis_conn, "late", high=True)
        return result

    monkeypatch.setattr(recovery, "acquire_group_lease", acquire_and_enqueue)
    assert _make_worker(redis_conn).dequeue_job_and_maintain_ttl(timeout=None) is None
    assert redis_conn.llen("rq:queue:queue_real_to_render") == 1
    assert redis_conn.get(task_group.DEFAULT_GROUP_LEASE_KEY) is None


def test_orphan_check_does_not_always_clean_registries(redis_conn, monkeypatch):
    worker = _make_worker(redis_conn)
    calls = []
    monkeypatch.setattr(worker, "recover_interrupted_jobs", lambda: calls.append("recover"))
    original = worker.clean_registries

    def count_cleanup():
        calls.append("full")
        original()

    monkeypatch.setattr(worker, "clean_registries", count_cleanup)
    assert worker.should_run_maintenance_tasks
    worker.run_maintenance_tasks()
    assert not worker.should_run_maintenance_tasks
    worker._next_recovery = 0
    assert worker.should_run_maintenance_tasks
    worker.run_maintenance_tasks()
    assert calls == ["recover", "full", "recover"]
    worker.last_cleaned_at -= timedelta(seconds=worker.maintenance_interval + 1)
    assert worker.should_run_maintenance_tasks
    worker.run_maintenance_tasks()
    assert calls[-2:] == ["recover", "full"]


@pytest.mark.parametrize("cancel", [False, True])
def test_one_second_poll_counts_redis_time_and_respects_cancel(redis_conn, monkeypatch, cancel):
    from test_tasks import RunningProvider, poll_settings

    settings = poll_settings(poll_interval=1, state_ttl=120, result_queue_key="test-results")
    monkeypatch.setattr(tasks, "get_settings", lambda: settings)
    monkeypatch.setattr(tasks, "stage_task_lock", _REAL_STAGE_TASK_LOCK)
    clock = [100.0]
    starts = []
    monkeypatch.setattr(tasks, "time", SimpleNamespace(
        monotonic=lambda: clock[0], time=lambda: clock[0],
        perf_counter=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + s),
    ))
    original = redis_conn.eval

    def delayed_eval(script, *args):
        if script == tasks._PERSIST_POLL:
            clock[0] += 0.38
        return original(script, *args)

    monkeypatch.setattr(redis_conn, "eval", delayed_eval)

    class Provider(SucceededProvider):
        def get_status(self, task_id):
            starts.append(clock[0])
            clock[0] += 0.1
            if len(starts) < 3:
                return RunningProvider().get_status(task_id)
            if cancel:
                redis_conn.set(task_group.generation_cancellation_key("fast"), "1", ex=60)
            return super().get_status(task_id)

    uploads = []
    monkeypatch.setattr(tasks, "provider_client", lambda model: Provider())
    monkeypatch.setattr(tasks, "object_storage", lambda: SimpleNamespace(
        upload_png=lambda *args: uploads.append(True),
    ))
    monkeypatch.setattr(tasks, "normalize_combined_render", lambda data: (b"png", (512, 512)))
    monkeypatch.setattr(tasks, "validate_combined_render_shape", lambda data: 1.0)
    monkeypatch.setattr(tasks, "enqueue_render_to_uv_once", lambda **kw: None)
    monkeypatch.setattr(tasks, "wait_for_render_to_uv", lambda log_id: "done:success")
    tasks.poll_real_to_render("fast", True, "provider", clock[0],
                              model_version=MODEL_VERSION, pipeline=PIPELINE_PAYLOAD)
    state = tasks.load_state("fast")
    assert starts == pytest.approx([100, 101, 102])
    assert state["terminal_status"] == ("cancelled" if cancel else "completed")
    assert state["poll_number"] == ("2" if cancel else "3")
    assert uploads == ([] if cancel else [True])
    assert 0 < redis_conn.ttl(tasks.state_key("fast")) <= 120


def test_stale_poll_cannot_replace_new_attempt_or_write_after_lock_loss(redis_conn, monkeypatch):
    monkeypatch.setattr(tasks, "get_settings", lambda: SimpleNamespace(state_ttl=120))
    tasks.save_state("stale", provider_task_id="new", progress=1)
    with _REAL_STAGE_TASK_LOCK("stale") as acquired:
        assert acquired
        assert not tasks._persist_poll("stale", "old", progress=99)
        redis_conn.set(task_group.stage_task_lock_key("stale"), "new-lock", ex=60)
        assert not tasks._persist_poll("stale", "new", progress=98)
    assert tasks.load_state("stale") == {"provider_task_id": "new", "progress": "1"}

def test_separate_provider_slots_keep_one_claim_and_one_queue(redis_conn):
    first = _enqueue_stage1(redis_conn, "slot-1")
    second = _enqueue_stage1(redis_conn, "slot-2")
    high = _enqueue_stage1(redis_conn, "slot-high", high=True)
    workers = [_make_worker(redis_conn, name=f"slot-worker-{i}") for i in range(3)]
    workers[1].group_lease_key = "test:lease:second"
    try:
        assert workers[0].dequeue_job_and_maintain_ttl(timeout=None)[0].id == high.id
        assert workers[1].dequeue_job_and_maintain_ttl(timeout=None)[0].id == first.id
        # Another consumer of slot zero cannot claim the remaining task.
        assert workers[2].dequeue_job_and_maintain_ttl(timeout=None) is None
        assert redis_conn.llen("rq:queue:queue_real_to_render") == 1
        workers[0]._release_active_group_lease()
        assert workers[2].dequeue_job_and_maintain_ttl(timeout=None)[0].id == second.id
        assert redis_conn.llen("rq:queue:queue_real_to_render") == 0
    finally:
        for worker in workers:
            worker._release_active_group_lease()


def test_inline_siblings_do_not_wait_for_unrelated_uv_and_keep_priority(redis_conn):
    _enqueue_stage1(redis_conn, "next")
    high = _enqueue_stage1(redis_conn, "paid", high=True)
    _enqueue_stage2(redis_conn, "unrelated")
    offline = _make_worker(redis_conn, "unavailable")
    offline.inline_ready = lambda: False
    assert offline.dequeue_job_and_maintain_ttl(timeout=None) is None
    a, b, duplicate = [_make_worker(redis_conn, f"slot-{i}") for i in range(3)]
    for w in (a, b, duplicate):
        w.inline_ready = lambda: True
    b.group_lease_key = "test:other-device"
    try:
        assert a.dequeue_job_and_maintain_ttl(timeout=None)[0].id == high.id
        assert duplicate.dequeue_job_and_maintain_ttl(timeout=None) is None
        assert b.dequeue_job_and_maintain_ttl(timeout=None)[0].args[0] == "next"
        assert redis_conn.llen("rq:queue:queue_render_to_uv") == 1
    finally:
        for w in (a, b, duplicate):
            w._release_active_group_lease()


def test_healthy_peers_need_no_full_job_or_recovery_lock(redis_conn,monkeypatch):
    job = _enqueue_stage1(redis_conn, "peer")
    redis_conn.lpop("rq:queue:queue_real_to_render")
    redis_conn.hset(job.key, mapping={"status":"started","worker_name":"live"})
    q=Queue("queue_real_to_render",connection=redis_conn)
    redis_conn.zadd(q.started_job_registry.key,{job.id+":exec":time.time()+240})
    redis_conn.hset(Worker.redis_worker_namespace_prefix+"live",
                    mapping={"current_job":job.id,"last_heartbeat":utcformat(datetime.now(timezone.utc))})
    def bad(*a,**kw):
        raise AssertionError("healthy peer should only require batched lookups")
    monkeypatch.setattr(Job,"fetch",bad)
    assert recovery.recover_interrupted_jobs(redis_conn,[q],75)==0



def test_drain_does_not_restart_scheduler(redis_conn, monkeypatch):
    worker = _make_worker(redis_conn, "draining")
    calls = []
    monkeypatch.setattr(worker, "recover_interrupted_jobs", lambda: calls.append("recovery"))
    worker._stop_requested = True
    worker.run_maintenance_tasks()
    assert calls == []


def test_stop_during_recovery_does_not_restart_scheduler(redis_conn, monkeypatch):
    worker = _make_worker(redis_conn, "draining-during-check")
    calls = []

    def stop():
        worker._stop_requested = True

    worker.scheduler = SimpleNamespace(
        _process=None, acquire_locks=lambda **kwargs: calls.append("scheduler")
    )
    monkeypatch.setattr(worker, "recover_interrupted_jobs", stop)
    worker.run_maintenance_tasks()
    assert worker._stop_requested and calls == []
