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

    recovered = recovery.recover_interrupted_jobs(
        redis_conn,
        [Queue("queue_real_to_render", connection=redis_conn)],
        orphan_grace_seconds=75,
        group_lease_key=task_group.DEFAULT_GROUP_LEASE_KEY,
    )
    assert recovered == 1
    assert redis_conn.get(task_group.DEFAULT_GROUP_LEASE_KEY) is None
    assert redis_conn.lrange("rq:queue:queue_real_to_render", 0, -1) == [job.id.encode()]
