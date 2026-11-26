from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from rq.job import Job, JobStatus
from rq.utils import utcformat

import recovery


class FakeConnection:
    def __init__(self, worker_data=None):
        self.worker_data = worker_data or {}
        self.pipeline_value = FakePipeline()

    def hgetall(self, key):
        return self.worker_data

    def pipeline(self):
        return self.pipeline_value


class FakePipeline:
    def __init__(self):
        self.executed = False
        self.explicit_transaction = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def execute(self):
        self.executed = True

    def multi(self):
        self.explicit_transaction = True


def test_worker_owns_job_only_with_current_fresh_heartbeat():
    now = datetime.now(timezone.utc)
    connection = FakeConnection(
        {
            b"current_job": b"job-1",
            b"last_heartbeat": utcformat(now - timedelta(seconds=10)).encode(),
        }
    )
    job = SimpleNamespace(id="job-1", worker_name="worker-1")

    assert recovery.worker_owns_job(
        connection,
        job,
        orphan_grace_seconds=75,
        now=now,
    )

    connection.worker_data[b"last_heartbeat"] = utcformat(
        now - timedelta(seconds=76)
    ).encode()
    assert not recovery.worker_owns_job(
        connection,
        job,
        orphan_grace_seconds=75,
        now=now,
    )


def test_worker_death_marker_makes_started_job_recoverable():
    now = datetime.now(timezone.utc)
    connection = FakeConnection(
        {
            b"current_job": b"job-1",
            b"last_heartbeat": utcformat(now).encode(),
            b"death": utcformat(now).encode(),
        }
    )
    job = SimpleNamespace(id="job-1", worker_name="worker-1")

    assert not recovery.worker_owns_job(
        connection,
        job,
        orphan_grace_seconds=75,
        now=now,
    )


def test_requeue_interrupted_job_removes_execution_and_resets_job(monkeypatch):
    deleted = []
    enqueued = []
    operations = []

    class FakeExecution:
        def __init__(self, id, job_id, connection):
            self.id = id
            self.job_id = job_id

        def delete(self, job, pipeline):
            assert pipeline.explicit_transaction is True
            operations.append("delete_execution")
            deleted.append((self.id, self.job_id, job.id))

    class FakeQueue:
        def enqueue_job(self, job, pipeline, at_front):
            assert pipeline.explicit_transaction is False
            pipeline.multi()
            operations.append("enqueue_job")
            enqueued.append((job.id, at_front))

    monkeypatch.setattr(recovery, "Execution", FakeExecution)
    connection = FakeConnection()
    now = datetime.now(timezone.utc)
    job = Job(id="job-1", connection=connection)
    job._status = JobStatus.STARTED
    job.worker_name = "dead-worker"
    job.started_at = now
    job.ended_at = now
    job.last_heartbeat = now
    job._exc_info = "old failure"
    job._cached_result = object()

    recovery.requeue_interrupted_job(
        connection,
        FakeQueue(),
        job,
        "execution-1",
    )

    assert deleted == [("execution-1", "job-1", "job-1")]
    assert enqueued == [("job-1", True)]
    assert operations == ["enqueue_job", "delete_execution"]
    assert job._status == JobStatus.QUEUED
    assert job.worker_name is None
    assert job.started_at is None
    assert job.ended_at is None
    assert job.last_heartbeat is None
    assert job._exc_info == ""
    assert job._cached_result is None
    assert connection.pipeline_value.executed is True


def test_recovering_worker_tolerates_transient_redis_errors_in_monitor_hooks(monkeypatch):
    import redis

    class FailingConnection:
        def hset(self, *args, **kwargs):
            raise redis.exceptions.ConnectionError("Connection refused")

    worker = object.__new__(recovery.RecoveringWorker)
    worker.name = "test-worker"
    worker.connection = FailingConnection()
    worker.log = recovery.logger
    worker._active_group_lease_token = "test-worker:tok"
    worker.group_lease_key = "skin_generation:active_group"
    worker.group_lease_ttl = 120

    # Must not raise when Redis tunnel briefly disconnects during monitor_work_horse.
    worker.set_current_job_working_time(0)

    monkeypatch.setattr(
        recovery.Worker,
        "maintain_heartbeats",
        lambda self, job: (_ for _ in ()).throw(
            redis.exceptions.ConnectionError("Connection refused")
        ),
    )
    monkeypatch.setattr(
        recovery,
        "renew_group_lease",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            redis.exceptions.ConnectionError("Connection refused")
        ),
    )
    worker.maintain_heartbeats(SimpleNamespace(id="job-1"))
