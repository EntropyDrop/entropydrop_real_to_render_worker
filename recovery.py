import logging
import time
import uuid
from datetime import datetime, timezone

import redis
from redis import Redis
from rq import Queue, Worker
from rq.exceptions import DequeueTimeout, NoSuchJobError
from rq.executions import Execution
from rq.job import Job, JobStatus
from rq.utils import as_text, parse_composite_key, utcparse
from rq.worker import WorkerStatus

from task_group import (
    DEFAULT_GROUP_LEASE_KEY,
    DEFAULT_STAGE2_QUEUE_BASE,
    acquire_group_lease,
    force_release_group_lease_for_worker,
    force_release_task_lock_for_worker,
    release_group_lease,
    renew_group_lease,
    stage2_has_pending_work,
)


RECOVERABLE_TASKS = {
    "tasks.submit_real_to_render",
    "tasks.poll_real_to_render",
    "tasks.resume_real_to_render",
}
logger = logging.getLogger("rq.worker")


def enforce_group_job_timeout(job, min_timeout: int | None) -> bool:
    """Ensure queued stage-1 jobs have enough timeout for the full task group."""
    if not min_timeout or min_timeout <= 0:
        return False
    if getattr(job, "func_name", None) not in RECOVERABLE_TASKS:
        return False
    current_timeout = getattr(job, "timeout", None)
    if current_timeout == -1:
        return False
    if current_timeout is not None and current_timeout >= min_timeout:
        return False
    job.timeout = min_timeout
    return True


def worker_owns_job(
    connection: Redis,
    job: Job,
    orphan_grace_seconds: int,
    now: datetime | None = None,
) -> bool:
    """Return whether the job's recorded worker is still actively heartbeating."""
    worker_name = getattr(job, "worker_name", None)
    if not worker_name:
        return False

    worker_key = f"{Worker.redis_worker_namespace_prefix}{worker_name}"
    raw = connection.hgetall(worker_key)
    if not raw:
        return False

    data = {
        as_text(key): as_text(value)
        for key, value in raw.items()
    }
    if data.get("death"):
        return False
    if data.get("current_job") != job.id:
        return False

    heartbeat = data.get("last_heartbeat")
    if not heartbeat:
        return False
    heartbeat_at = utcparse(heartbeat)
    current_time = now or datetime.now(timezone.utc)
    return (
        current_time - heartbeat_at
    ).total_seconds() <= orphan_grace_seconds


def _extract_stage1_log_id(job: Job) -> str | None:
    try:
        if job.args:
            return str(job.args[0])
    except Exception:
        pass
    job_id = getattr(job, "id", "") or ""
    for suffix in ("_real_to_render_resume", "_real_to_render"):
        if job_id.startswith("generation_") and job_id.endswith(suffix):
            return job_id[len("generation_") : -len(suffix)]
    if job_id.startswith("real_to_render_poll_"):
        body = job_id[len("real_to_render_poll_") :]
        if "_" in body:
            return body.rsplit("_", 1)[0]
    return None


def requeue_interrupted_job(
    connection: Redis,
    queue: Queue,
    job: Job,
    execution_id: str,
) -> None:
    """Remove a dead execution and put its original job back at queue front."""
    execution = Execution(
        id=execution_id,
        job_id=job.id,
        connection=connection,
    )
    job._status = JobStatus.QUEUED
    job.worker_name = None
    job.started_at = None
    job.ended_at = None
    job.last_heartbeat = None
    job._exc_info = ""
    job._cached_result = None

    with connection.pipeline() as pipeline:
        # RQ initializes the supplied pipeline with MULTI from
        # Queue.enqueue_job(). Redis-py rejects MULTI if commands were queued
        # first, so the old execution must be deleted only after RQ has put
        # the pipeline into transaction mode. Both operations are still
        # committed atomically by the single execute() below.
        queue.enqueue_job(job, pipeline=pipeline, at_front=True)
        execution.delete(job, pipeline)
        pipeline.execute()


def recover_interrupted_jobs(
    connection: Redis,
    queues: list[Queue],
    orphan_grace_seconds: int,
    group_lease_key: str = DEFAULT_GROUP_LEASE_KEY,
) -> int:
    """Requeue real-to-render jobs whose owning RQ worker has disappeared."""
    recovered = 0
    with connection.pipeline(transaction=False) as pipe:
        for queue in queues:
            pipe.zrange(queue.started_job_registry.key, 0, -1)
        snapshots = pipe.execute()
    # Avoid fetching, locking and refreshing every active job over the WAN.
    # This is only a fast negative test. Recheck all suspected orphans under
    # the existing recovery lock below, including a fresh worker heartbeat.
    candidates = [(q, *parse_composite_key(as_text(raw)))
                  for q, entries in zip(queues, snapshots) for raw in entries]
    if not candidates:
        return 0
    with connection.pipeline(transaction=False) as pipe:
        for _, job_id, _ in candidates:
            pipe.hmget(Job.key_for(job_id), "status", "worker_name")
        owners = pipe.execute()
    live = set()
    known = {owner for status, owner in owners if status and
             as_text(status) == "started" and owner}
    if known:
        with connection.pipeline(transaction=False) as pipe:
            for owner in known:
                pipe.hmget(Worker.redis_worker_namespace_prefix + as_text(owner),
                           "death", "current_job", "last_heartbeat")
            heartbeats = pipe.execute()
        now = datetime.now(timezone.utc)
        for owner, (death, current, stamp) in zip(known, heartbeats):
            if not death and current and stamp:
                if (now - utcparse(as_text(stamp))).total_seconds() <= orphan_grace_seconds:
                    live.add((owner, as_text(current)))
    for (queue, job_id, execution_id), (_, owner) in zip(candidates, owners):
        registry = queue.started_job_registry
        if (owner, job_id) in live:
            continue
        try:
            job = Job.fetch(job_id, connection=connection)
        except NoSuchJobError:
            continue
        if job.func_name not in RECOVERABLE_TASKS:
            continue

        lock = connection.lock(
            f"real_to_render:recovery:{job_id}",
            timeout=30,
            blocking_timeout=0,
        )
        if not lock.acquire(blocking=False):
            continue
        try:
            composite_key = f"{job_id}:{execution_id}"
            if connection.zscore(registry.key, composite_key) is None:
                continue
            job.refresh()
            if job.get_status(refresh=False) != JobStatus.STARTED:
                continue
            if worker_owns_job(
                connection,
                job,
                orphan_grace_seconds,
            ):
                continue
            dead_worker_name = getattr(job, "worker_name", None)
            log_id = _extract_stage1_log_id(job)
            if dead_worker_name and log_id:
                try:
                    force_release_task_lock_for_worker(
                        connection,
                        log_id,
                        dead_worker_name,
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to release stage task lock for %s (dead worker %s): %s",
                        log_id,
                        dead_worker_name,
                        exc,
                    )
            requeue_interrupted_job(
                connection,
                queue,
                job,
                execution_id,
            )
            if dead_worker_name:
                try:
                    force_release_group_lease_for_worker(
                        connection,
                        group_lease_key,
                        dead_worker_name,
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to release group lease for dead worker %s: %s",
                        dead_worker_name,
                        exc,
                    )
            recovered += 1
            logger.warning(
                "Recovered interrupted real-to-render job %s from %s",
                job_id,
                queue.name,
            )
        finally:
            lock.release()
    return recovered


class RecoveringWorker(Worker):
    """RQ worker that serializes Stage 1 + Stage 2 as one task group."""

    def __init__(
        self,
        *args,
        orphan_grace_seconds: int,
        group_job_timeout: int | None = 3600,
        stage2_queue_base: str = DEFAULT_STAGE2_QUEUE_BASE,
        group_lease_key: str = DEFAULT_GROUP_LEASE_KEY,
        group_lease_ttl: int = 120,
        group_gate_poll_interval: float = 1.0,
        recovery_interval: int = 15,
        inline_ready=None,
        **kwargs,
    ):
        self.inline_ready = inline_ready
        self.recovery_interval = recovery_interval
        self._next_recovery = 0.0
        self.orphan_grace_seconds = orphan_grace_seconds
        self.group_job_timeout = group_job_timeout
        self.stage2_queue_base = stage2_queue_base
        self.group_lease_key = group_lease_key
        self.group_lease_ttl = group_lease_ttl
        self.group_gate_poll_interval = group_gate_poll_interval
        self._active_group_lease_token: str | None = None
        super().__init__(*args, **kwargs)
        self.job_monitoring_interval = min(
            self.job_monitoring_interval,
            max(10, self.group_lease_ttl // 4),
        )

    def recover_interrupted_jobs(self) -> int:
        return recover_interrupted_jobs(
            self.connection,
            self.queues,
            self.orphan_grace_seconds,
            group_lease_key=self.group_lease_key,
        )

    @property
    def should_run_maintenance_tasks(self):
        return time.monotonic() >= self._next_recovery or super().should_run_maintenance_tasks

    def run_maintenance_tasks(self):
        # RQ runs maintenance before testing the warm-stop flag. Starting a
        # fresh scheduler here can strand teardown waiting for its child.
        if self._stop_requested:
            return
        # Recover before RQ can expire abandoned executions. Check scheduler
        # health on the short interval even between full cleanups.
        self.recover_interrupted_jobs()
        self._next_recovery = time.monotonic() + self.recovery_interval
        if self._stop_requested:
            return
        if super().should_run_maintenance_tasks:
            super().run_maintenance_tasks()
        elif self.scheduler and (
            not self.scheduler._process or not self.scheduler._process.is_alive()
        ):
            self.scheduler.acquire_locks(auto_start=True)

    def _has_queued_stage1_job(self) -> bool:
        with self.connection.pipeline() as pipe:
            for queue in self._ordered_queues:
                pipe.llen(queue.key)
            counts = pipe.execute()
        return any(int(count or 0) > 0 for count in counts)

    def _release_active_group_lease(self) -> None:
        token = self._active_group_lease_token
        if not token:
            return
        self._active_group_lease_token = None
        try:
            release_group_lease(self.connection, self.group_lease_key, token)
        except Exception as exc:
            self.log.warning(
                "Worker %s: failed to release active group lease: %s",
                self.name,
                exc,
            )

    def dequeue_job_and_maintain_ttl(
        self,
        timeout: int | None,
        max_idle_time: int | None = None,
    ) -> tuple[Job, Queue] | None:
        """Acquire the device lease after checking queue mode or local readiness.

        Keeping waiting jobs in Redis until the prior task group finishes both
        Stage 1 and Stage 2 guarantees:
        - serial generation and UV inference within the same lease;
        - no premature submission to the provider's internal queue, and
        - Pro priority promotions always take effect ahead of queued normal jobs.
        """
        qnames = ",".join(self.queue_names())
        self.set_state(WorkerStatus.IDLE)
        self.procline("Listening on " + qnames)
        self.log.debug(
            "Worker %s: *** Listening on %s (task-group gated by %s)...",
            self.name,
            qnames,
            self.stage2_queue_base,
        )
        connection_wait_time = 1.0
        idle_since = time.monotonic()
        last_heartbeat = 0.0
        heartbeat_interval = max(10.0, min(30.0, self.group_lease_ttl / 4.0))

        while True:
            if self._stop_requested:
                return None

            acquired_token: str | None = None
            try:
                now_mono = time.monotonic()
                if now_mono - last_heartbeat >= heartbeat_interval:
                    self.heartbeat()
                    last_heartbeat = now_mono

                if self.should_run_maintenance_tasks:
                    self.run_maintenance_tasks()

                if not self._has_queued_stage1_job():
                    if timeout is None:
                        return None
                    if (
                        max_idle_time is not None
                        and (time.monotonic() - idle_since) >= max_idle_time
                    ):
                        return None
                    time.sleep(self.group_gate_poll_interval)
                    continue

                if self.inline_ready is not None:
                    # Do not claim on behalf of a cold or unhealthy device.
                    if not self.inline_ready():
                        if timeout is None or (max_idle_time is not None and
                                time.monotonic() - idle_since >= max_idle_time):
                            return None
                        time.sleep(max(2, self.group_gate_poll_interval))
                        continue
                elif stage2_has_pending_work(
                    self.connection,
                    self.stage2_queue_base,
                ):
                    self.log.debug(
                        "Worker %s: stage-2 %s has active work; deferring stage-1 dequeue",
                        self.name,
                        self.stage2_queue_base,
                    )
                    if timeout is None:
                        return None
                    if (
                        max_idle_time is not None
                        and (time.monotonic() - idle_since) >= max_idle_time
                    ):
                        return None
                    time.sleep(self.group_gate_poll_interval)
                    continue

                candidate_token = f"{self.name}:{uuid.uuid4().hex}"
                if not acquire_group_lease(
                    self.connection,
                    self.group_lease_key,
                    candidate_token,
                    self.group_lease_ttl,
                ):
                    self.log.debug(
                        "Worker %s: active task-group lease is held; waiting",
                        self.name,
                    )
                    if timeout is None:
                        return None
                    if (
                        max_idle_time is not None
                        and (time.monotonic() - idle_since) >= max_idle_time
                    ):
                        return None
                    time.sleep(self.group_gate_poll_interval)
                    continue
                acquired_token = candidate_token

                # Re-verify stage 2 under the lease to close the race where
                # another worker enqueued stage 2 right before we acquired it.
                if self.inline_ready is None and stage2_has_pending_work(
                    self.connection,
                    self.stage2_queue_base,
                ):
                    release_group_lease(
                        self.connection,
                        self.group_lease_key,
                        acquired_token,
                    )
                    acquired_token = None
                    if timeout is None:
                        return None
                    if (
                        max_idle_time is not None
                        and (time.monotonic() - idle_since) >= max_idle_time
                    ):
                        return None
                    time.sleep(self.group_gate_poll_interval)
                    continue

                result = self.queue_class.dequeue_any(
                    self._ordered_queues,
                    None,
                    connection=self.connection,
                    job_class=self.job_class,
                    serializer=self.serializer,
                    death_penalty_class=self.death_penalty_class,
                )
                if result is None:
                    release_group_lease(
                        self.connection,
                        self.group_lease_key,
                        acquired_token,
                    )
                    acquired_token = None
                    if timeout is None:
                        return None
                    time.sleep(self.group_gate_poll_interval)
                    continue

                job, queue = result
                self._active_group_lease_token = acquired_token
                acquired_token = None
                self.reorder_queues(reference_queue=queue)
                job.redis_server_version = self.get_redis_server_version()
                if self.log_job_description:
                    self.log.info(
                        "%s: %s (%s)", queue.name, job.description, job.id
                    )
                else:
                    self.log.info("%s: %s", queue.name, job.id)
                self.heartbeat()
                return result

            except DequeueTimeout:
                if acquired_token:
                    release_group_lease(
                        self.connection,
                        self.group_lease_key,
                        acquired_token,
                    )
                if (
                    max_idle_time is not None
                    and (time.monotonic() - idle_since) >= max_idle_time
                ):
                    return None
            except (
                redis.exceptions.ConnectionError,
                redis.exceptions.TimeoutError,
            ) as conn_err:
                if acquired_token:
                    try:
                        release_group_lease(
                            self.connection,
                            self.group_lease_key,
                            acquired_token,
                        )
                    except Exception:
                        pass
                self.log.error(
                    "Worker %s: Redis error while waiting for task group: %s retrying in %d seconds...",
                    self.name,
                    conn_err,
                    connection_wait_time,
                )
                time.sleep(connection_wait_time)
                connection_wait_time = min(
                    connection_wait_time * self.exponential_backoff_factor,
                    self.max_connection_wait_time,
                )
            except BaseException:
                if acquired_token:
                    try:
                        release_group_lease(
                            self.connection,
                            self.group_lease_key,
                            acquired_token,
                        )
                    except Exception:
                        pass
                raise

    def execute_job(self, job: Job, queue: Queue):
        previous_timeout = getattr(job, "timeout", None)
        if (
            enforce_group_job_timeout(job, self.group_job_timeout)
            and previous_timeout != job.timeout
        ):
            self.log.warning(
                "Worker %s: overriding task-group timeout for job %s from %s to %s",
                self.name,
                job.id,
                previous_timeout,
                job.timeout,
            )
        try:
            return super().execute_job(job, queue)
        finally:
            self._release_active_group_lease()

    def set_current_job_working_time(
        self,
        current_job_working_time: float,
        pipeline=None,
    ):
        if pipeline is not None:
            return super().set_current_job_working_time(
                current_job_working_time,
                pipeline=pipeline,
            )
        try:
            return super().set_current_job_working_time(
                current_job_working_time,
                pipeline=None,
            )
        except (
            redis.exceptions.ConnectionError,
            redis.exceptions.TimeoutError,
        ) as exc:
            self.log.warning(
                "Worker %s: transient Redis error updating current_job_working_time: %s",
                self.name,
                exc,
            )

    def maintain_heartbeats(self, job: Job):
        try:
            super().maintain_heartbeats(job)
        except (
            redis.exceptions.ConnectionError,
            redis.exceptions.TimeoutError,
        ) as exc:
            self.log.warning(
                "Worker %s: transient Redis error maintaining heartbeats for %s: %s",
                self.name,
                job.id,
                exc,
            )
        if self._active_group_lease_token:
            try:
                renew_group_lease(
                    self.connection,
                    self.group_lease_key,
                    self._active_group_lease_token,
                    self.group_lease_ttl,
                )
            except Exception as exc:
                self.log.warning(
                    "Worker %s: failed to renew active group lease: %s",
                    self.name,
                    exc,
                )

    def teardown(self):
        self._release_active_group_lease()
        super().teardown()
