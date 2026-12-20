"""Task-group Redis coordination shared by the stage-1 worker and recovery loop.

Stage 1 (real_to_render) and Stage 2 (render_to_uv) share a task group.
This module provides:
- an atomic Redis lease (`skin_generation:active_group`) ensuring at most one
  task group executes across workers that use the same lease key;
- live inspection of `[high_]queue_render_to_uv` (tolerating stale/dead RQ
  worker registrations left behind after Redis tunnel disconnects); and
- stage-2 completion detection combining the explicit GPU-worker completion
  marker with RQ job state and user cancellation markers.
"""

from __future__ import annotations

import logging
import time

from redis import Redis
from rq import Queue, Worker
from rq.exceptions import InvalidJobOperation, NoSuchJobError
from rq.job import Job
from rq.utils import as_text


logger = logging.getLogger("rq.worker")

CANCELLATION_KEY_PREFIX = "generation:cancelled:"
RENDER_TO_UV_DONE_KEY_PREFIX = "generation:render_to_uv:done:"
TASK_LOCK_KEY_PREFIX = "real_to_render:task_lock:"
DEFAULT_GROUP_LEASE_KEY = "skin_generation:active_group"
DEFAULT_STAGE2_QUEUE_BASE = "queue_render_to_uv"
RENDER_TO_UV_TERMINAL_JOB_STATUSES = frozenset(
    {"finished", "failed", "stopped", "canceled"}
)

RENEW_LEASE_SCRIPT = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("expire", KEYS[1], tonumber(ARGV[2]))
end
return 0
"""

RELEASE_LEASE_SCRIPT = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("del", KEYS[1])
end
return 0
"""

FORCE_RELEASE_WORKER_LEASE_SCRIPT = """
local current = redis.call("get", KEYS[1])
if current and string.sub(current, 1, #ARGV[1]) == ARGV[1] then
    return redis.call("del", KEYS[1])
end
return 0
"""


def make_render_to_uv_job_id(log_id: str) -> str:
    return f"generation_{log_id}_render_to_uv"


def generation_cancellation_key(log_id: str) -> str:
    return f"{CANCELLATION_KEY_PREFIX}{log_id}"


def render_to_uv_done_key(log_id: str) -> str:
    return f"{RENDER_TO_UV_DONE_KEY_PREFIX}{log_id}"


def stage_task_lock_key(log_id: str) -> str:
    return f"{TASK_LOCK_KEY_PREFIX}{log_id}"


def stage2_queue_names(
    stage2_queue_base: str = DEFAULT_STAGE2_QUEUE_BASE,
) -> tuple[str, str]:
    return (f"high_{stage2_queue_base}", stage2_queue_base)


def is_generation_cancelled(connection: Redis, log_id: str) -> bool:
    try:
        return bool(connection.exists(generation_cancellation_key(log_id)))
    except Exception as exc:
        # Never mistake a transient Redis disconnect for a user cancellation.
        logger.warning(
            "Failed to check cancellation marker for %s: %s", log_id, exc
        )
        return False


def get_render_to_uv_done(connection: Redis, log_id: str) -> str | None:
    raw = connection.get(render_to_uv_done_key(log_id))
    if raw is None:
        return None
    return as_text(raw)


def clear_render_to_uv_done(connection: Redis, log_id: str) -> None:
    connection.delete(render_to_uv_done_key(log_id))


def acquire_group_lease(
    connection: Redis,
    lease_key: str,
    token: str,
    ttl_seconds: int,
) -> bool:
    return bool(connection.set(lease_key, token, nx=True, ex=ttl_seconds))


def renew_group_lease(
    connection: Redis,
    lease_key: str,
    token: str,
    ttl_seconds: int,
) -> bool:
    return bool(
        connection.eval(
            RENEW_LEASE_SCRIPT,
            1,
            lease_key,
            token,
            int(ttl_seconds),
        )
    )


def release_group_lease(
    connection: Redis,
    lease_key: str,
    token: str,
) -> bool:
    return bool(
        connection.eval(
            RELEASE_LEASE_SCRIPT,
            1,
            lease_key,
            token,
        )
    )


def force_release_group_lease_for_worker(
    connection: Redis,
    lease_key: str,
    worker_name: str,
) -> bool:
    if not worker_name:
        return False
    return bool(
        connection.eval(
            FORCE_RELEASE_WORKER_LEASE_SCRIPT,
            1,
            lease_key,
            f"{worker_name}:",
        )
    )


def force_release_task_lock_for_worker(
    connection: Redis,
    log_id: str,
    worker_name: str,
) -> bool:
    if not log_id or not worker_name:
        return False
    return bool(
        connection.eval(
            FORCE_RELEASE_WORKER_LEASE_SCRIPT,
            1,
            stage_task_lock_key(log_id),
            f"{worker_name}:",
        )
    )


def _extract_log_id(job: Job | None, job_id: str) -> str | None:
    try:
        if job is not None and job.args:
            return str(job.args[0])
    except Exception:
        pass
    if job_id.startswith("generation_") and job_id.endswith("_render_to_uv"):
        return job_id[len("generation_") : -len("_render_to_uv")]
    return None


def _job_status_value(job: Job) -> str | None:
    status = job.get_status(refresh=False)
    if status is None:
        return None
    return str(getattr(status, "value", status))


def _wip_member_job_id(member: str) -> str:
    return member.rsplit(":", 1)[0] if ":" in member else member


def is_stage2_started_entry_live(
    connection: Redis,
    job_id: str,
    expiry_score: float,
    now_ts: float | None = None,
) -> bool:
    """Return whether a render_to_uv StartedJobRegistry entry is genuinely live.

    The GPU UV worker subclasses RQ's SimpleWorker, which records a single
    heartbeat TTL covering the full job timeout rather than updating
    `last_heartbeat` periodically from a monitor parent. We therefore validate
    the execution expiry timestamp alongside the worker's live Redis hash and
    explicit completion markers, ignoring stale/incomplete worker registrations
    left behind by tunnel disconnects.
    """
    current_ts = time.time() if now_ts is None else now_ts
    if expiry_score <= current_ts:
        return False

    try:
        job = Job.fetch(job_id, connection=connection)
    except NoSuchJobError:
        return False

    log_id = _extract_log_id(job, job_id)
    if log_id and get_render_to_uv_done(connection, log_id) is not None:
        return False

    if _job_status_value(job) != "started":
        return False

    worker_name = getattr(job, "worker_name", None)
    if not worker_name:
        return False

    worker_key = f"{Worker.redis_worker_namespace_prefix}{worker_name}"
    raw_worker = connection.hgetall(worker_key)
    if not raw_worker:
        return False

    worker_data = {
        as_text(key): as_text(value)
        for key, value in raw_worker.items()
    }
    if worker_data.get("death"):
        return False
    if worker_data.get("current_job") != job.id:
        return False
    return True


def _stage2_job_is_pending(
    connection: Redis,
    job_id: str,
    expected_statuses: set[str] | frozenset[str],
) -> bool:
    try:
        job = Job.fetch(job_id, connection=connection)
    except NoSuchJobError:
        return False

    log_id = _extract_log_id(job, job_id)
    if log_id and get_render_to_uv_done(connection, log_id) is not None:
        return False
    if log_id and is_generation_cancelled(connection, log_id):
        return False

    return _job_status_value(job) in expected_statuses


def stage2_has_pending_work(
    connection: Redis,
    stage2_queue_base: str = DEFAULT_STAGE2_QUEUE_BASE,
    now_ts: float | None = None,
) -> bool:
    """Return True if any non-cancelled, live stage-2 UV job is pending/running."""
    current_ts = time.time() if now_ts is None else now_ts

    # Read both priorities in one snapshot. A queue -> WIP transition must
    # not disappear between separate reads. Keep detailed liveness checks
    # for occupied registries, including cancelled and stale entries.
    with connection.pipeline(transaction=True) as pipe:
        for name in stage2_queue_names(stage2_queue_base):
            queue = Queue(name, connection=connection)
            pipe.lrange(queue.intermediate_queue_key, 0, -1)
            pipe.lrange(queue.key, 0, -1)
            pipe.zrange(queue.started_job_registry.key, 0, -1, withscores=True)
            pipe.zrange(queue.scheduled_job_registry.key, 0, -1)
            pipe.zrange(queue.deferred_job_registry.key, 0, -1)
        snapshot = pipe.execute()

    for i in range(0, len(snapshot), 5):
        intermediate, queued, started, scheduled, deferred = snapshot[i:i + 5]
        for members, expected in (
            (intermediate, {"queued", "started"}),
            (queued, {"queued"}),
            (scheduled, {"scheduled"}),
            (deferred, {"deferred"}),
        ):
            for member in members:
                if _stage2_job_is_pending(connection, as_text(member), expected):
                    return True
        for member, score in started:
            if is_stage2_started_entry_live(
                connection, _wip_member_job_id(as_text(member)), float(score),
                now_ts=current_ts,
            ):
                return True

    return False


def check_render_to_uv_status(
    connection: Redis,
    log_id: str,
    stage2_queue_base: str = DEFAULT_STAGE2_QUEUE_BASE,
    now_ts: float | None = None,
) -> tuple[bool, str]:
    """Check whether `log_id`'s stage-2 render_to_uv job has reached a terminal state.

    Returns `(is_done, reason)`.
    """
    current_ts = time.time() if now_ts is None else now_ts

    job_id = make_render_to_uv_job_id(log_id)
    with connection.pipeline(transaction=True) as pipe:
        pipe.get(render_to_uv_done_key(log_id))
        pipe.hmget(Job.key_for(job_id), "status", "origin", "worker_name")
        pipe.exists(generation_cancellation_key(log_id))
        marker, (raw_status, origin, worker), cancelled = pipe.execute()
    if marker is not None:
        return True, f"done:{as_text(marker)}"
    if not raw_status:
        # A missing status field on an existing hash is not a completion.
        if connection.exists(Job.key_for(job_id)):
            return False, "unknown"
        marker = get_render_to_uv_done(connection, log_id)
        return True, f"done:{marker}" if marker is not None else "job_missing"

    status = as_text(raw_status)
    if status in RENDER_TO_UV_TERMINAL_JOB_STATUSES:
        return True, f"job_{status}"

    if status == "started":
        if worker:
            queues = (as_text(origin),) if origin else stage2_queue_names(stage2_queue_base)
            key = f"{Worker.redis_worker_namespace_prefix}{as_text(worker)}"
            with connection.pipeline(transaction=True) as pipe:
                pipe.hmget(key, "current_job", "death")
                for name in queues:
                    wip = Queue(name, connection=connection).started_job_registry.key
                    pipe.zrange(wip, 0, -1, withscores=True)
                (current, death), *registries = pipe.execute()
            if current and as_text(current) == job_id and not death and any(
                _wip_member_job_id(as_text(member)) == job_id and score > current_ts
                for entries in registries for member, score in entries
            ):
                return False, "started"
        done_marker = get_render_to_uv_done(connection, log_id)
        if done_marker is not None:
            return True, f"done:{done_marker}"
        if is_generation_cancelled(connection, log_id):
            return True, "cancelled_stale_started"
        return True, "started_stale"

    if status in {"queued", "scheduled", "deferred"}:
        if cancelled:
            try:
                job = Job.fetch(job_id, connection=connection)
                if _job_status_value(job) == "started":
                    return False, "started"
                job.cancel()
            except (InvalidJobOperation, NoSuchJobError):
                pass
            except Exception as exc:
                logger.warning(
                    "Failed to cancel stage-2 job %s: %s", job_id, exc
                )
            return True, "cancelled"
        return False, status

    return False, str(status or "unknown")
