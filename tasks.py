import json
import hashlib
import logging
import time
import traceback
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import timedelta
from functools import lru_cache, wraps
from pathlib import Path
from collections.abc import Mapping
from typing import Iterator

import requests
from redis import Redis
from redis.exceptions import LockNotOwnedError, RedisError
from rq import Queue, Retry, get_current_job
from rq.exceptions import NoSuchJobError
from rq.job import Callback, Job

from config import get_settings
from provider_routes import routes
from images import (
    InvalidShapeError,
    image_data_url,
    normalize_combined_render,
    template_data_urls,
    validate_combined_render_shape,
)
from provider import (
    is_network_error,
    ProviderStatus,
    ProviderTaskFailure,
    RealToRenderProvider,
    TERMINAL_FAILURE_STATUSES,
    VIOLATION_ERROR_MESSAGE,
)
from storage import ObjectStorage
from intermediate_cache import write_intermediate_cache
from queue_priority import effective_queue_prefix
from task_group import (
    DEFAULT_STAGE2_QUEUE_BASE,
    check_render_to_uv_status,
    clear_render_to_uv_done,
    get_render_to_uv_done,
    render_to_uv_done_key,
    generation_cancellation_key,
    is_generation_cancelled,
    make_render_to_uv_job_id,
    stage_task_lock_key,
)


STAGE = "real_to_render"
MAX_AUTOMATIC_RETRIES = 3
UNKNOWN_ERROR_MESSAGE = "The request failed for an unknown reason."
REFUNDED_CREDITS_MESSAGE = "Your credits have been refunded. Please try again."
BYTES_PER_MB = 1024 * 1024
TERMINAL_GROUP_STATUSES = frozenset({"failed", "completed", "cancelled"})
logger = logging.getLogger("rq.job")
_active_stage_task = ContextVar("active_stage_task", default=None)
_active_stage_lock = ContextVar("active_stage_lock", default=None)
_active_stage_lock_timeout = ContextVar("active_stage_lock_timeout", default=380)
_next_stage_renewal = ContextVar("next_stage_renewal", default=0.0)


def _stage_lock_timeout() -> int:
    settings = get_settings()
    base_timeout = getattr(settings, "job_timeout", 320) + 60
    lease_ttl = getattr(settings, "group_lease_ttl", 120)
    return max(base_timeout, lease_ttl * 2)


def _extend_stage_lock() -> None:
    lock = _active_stage_lock.get()
    now = time.monotonic()
    if lock is None or now < _next_stage_renewal.get():
        return
    try:
        timeout = _active_stage_lock_timeout.get()
        lock.extend(timeout, replace_ttl=True)
        _next_stage_renewal.set(now + min(20.0, timeout / 4))
    except Exception as exc:
        logger.debug("Failed to extend stage task lock: %s", exc)


def _stage_task_lock_token() -> str:
    current_job = get_current_job()
    worker_name = (
        getattr(current_job, "worker_name", None)
        if current_job is not None
        else None
    )
    suffix = uuid.uuid4().hex
    if worker_name:
        return f"{worker_name}:{suffix}"
    return suffix


def _front_of_queue_retry(max_retries: int, interval: int) -> Retry:
    try:
        return Retry(
            max=max_retries,
            interval=interval,
            enqueue_at_front=True,
        )
    except TypeError:
        return Retry(max=max_retries, interval=interval)


def _mark_current_job_enqueue_at_front_on_retry() -> None:
    """Persist front-of-queue retry flags for RQ 2.x Retry return values.

    RQ 2.10's Job._handle_retry_result() schedules the retry without copying
    Retry.enqueue_at_front onto the job hash, causing RQScheduler to re-enqueue
    recovered jobs at the tail of the queue unless the hash flags are persisted.
    """
    current_job = get_current_job()
    if current_job is None:
        return
    current_job.enqueue_at_front = True
    current_job.enqueue_at_front_on_retry = True
    try:
        conn = getattr(current_job, "connection", None) or redis_connection()
        conn.hset(
            current_job.key,
            mapping={
                "enqueue_at_front": "1",
                "enqueue_at_front_on_retry": "1",
            },
        )
    except Exception as exc:
        logger.warning(
            "Failed to persist enqueue_at_front_on_retry for job %s: %s",
            getattr(current_job, "id", "<unknown>"),
            exc,
        )


@contextmanager
def stage_task_lock(log_id: str) -> Iterator[bool]:
    """Serialize duplicate jobs so they cannot spend the same retry twice."""
    if _active_stage_task.get() == log_id:
        yield True
        return
    timeout = _stage_lock_timeout()
    lock = redis_connection().lock(
        stage_task_lock_key(log_id),
        timeout=timeout,
        blocking_timeout=0,
    )
    if not lock.acquire(blocking=False, token=_stage_task_lock_token()):
        yield False
        return
    task_token = _active_stage_task.set(log_id)
    lock_token = _active_stage_lock.set(lock)
    timeout_token = _active_stage_lock_timeout.set(timeout)
    renewal_token = _next_stage_renewal.set(time.monotonic() + min(20.0, timeout / 4))
    try:
        yield True
    finally:
        _next_stage_renewal.reset(renewal_token)
        _active_stage_lock_timeout.reset(timeout_token)
        _active_stage_lock.reset(lock_token)
        _active_stage_task.reset(task_token)
        try:
            lock.release()
        except (LockNotOwnedError, RedisError):
            pass


def serialized_stage_task(function):
    @wraps(function)
    def wrapped(log_id, *args, **kwargs):
        with stage_task_lock(log_id) as acquired:
            if acquired:
                return function(log_id, *args, **kwargs)
            # A recovered job may outlive its dead worker's lock. Keep it at the
            # front of the queue until the lock clears instead of sending it to
            # the back behind waiting tasks.
            _mark_current_job_enqueue_at_front_on_retry()
            logger.warning(
                "Stage lock contended for %s; scheduling front-of-queue retry",
                log_id,
            )
            lock_lifetime = _stage_lock_timeout()
            return _front_of_queue_retry(
                max_retries=lock_lifetime // 5 + 2,
                interval=5,
            )
    return wrapped


@dataclass(frozen=True)
class SkinPipelineParams:
    prompt_file: str
    template_files: tuple[str, ...]
    provider_model: str
    image_size: str
    aspect_ratio: str
    dense_uv_checkpoint_file: str
    DMR_mappings_dir: str
    seed: int | None = None

    @classmethod
    def from_payload(
        cls,
        payload: Mapping[str, object],
    ) -> "SkinPipelineParams":
        if not isinstance(payload, Mapping):
            raise ValueError("Missing or invalid skin pipeline parameters")
        try:
            seed = payload.get("seed")
            if seed is not None and (type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF):
                raise ValueError("seed must be an integer in [0, 4294967295]")
            template_files = payload["template_files"]
            string_fields = {
                name: payload[name]
                for name in (
                    "prompt_file",
                    "provider_model",
                    "image_size",
                    "aspect_ratio",
                    "dense_uv_checkpoint_file",
                    "DMR_mappings_dir",
                )
            }
            if (
                not isinstance(template_files, (list, tuple))
                or any(not isinstance(item, str) for item in template_files)
                or any(
                    not isinstance(value, str)
                    for value in string_fields.values()
                )
            ):
                raise TypeError("pipeline fields have invalid types")
            pipeline = cls(
                prompt_file=string_fields["prompt_file"],
                template_files=tuple(template_files),
                provider_model=string_fields["provider_model"],
                image_size=string_fields["image_size"],
                aspect_ratio=string_fields["aspect_ratio"],
                dense_uv_checkpoint_file=string_fields[
                    "dense_uv_checkpoint_file"
                ],
                DMR_mappings_dir=string_fields["DMR_mappings_dir"],
                seed=seed,
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"Missing or invalid skin pipeline parameters: {exc}"
            ) from exc
        if not pipeline.template_files or any(
            not value
            for value in (
                pipeline.prompt_file,
                *pipeline.template_files,
                pipeline.provider_model,
                pipeline.image_size,
                pipeline.aspect_ratio,
                pipeline.dense_uv_checkpoint_file,
                pipeline.DMR_mappings_dir,
            )
        ):
            raise ValueError("Skin pipeline parameters must not be empty")
        return pipeline

    def to_payload(self) -> dict[str, object]:
        payload = {
            "prompt_file": self.prompt_file,
            "template_files": list(self.template_files),
            "provider_model": self.provider_model,
            "image_size": self.image_size,
            "aspect_ratio": self.aspect_ratio,
            "dense_uv_checkpoint_file": self.dense_uv_checkpoint_file,
            "DMR_mappings_dir": self.DMR_mappings_dir,
        }
        if self.seed is not None:
            payload["seed"] = self.seed
        return payload


def _resource_path(root: str, filename: str, kind: str) -> Path:
    relative = Path(filename)
    if relative.is_absolute() or len(relative.parts) != 1:
        raise ValueError(
            f"Pipeline {kind} must be a bare filename: {filename!r}"
        )
    return Path(root) / relative


@lru_cache(maxsize=None)
def _load_stage1_assets(
    pipeline: SkinPipelineParams,
    prompts_root_dir: str,
    templates_root_dir: str,
) -> tuple[str, tuple[Path, ...]]:
    prompt_path = _resource_path(
        prompts_root_dir, pipeline.prompt_file, "prompt_file"
    )
    template_paths = tuple(
        _resource_path(templates_root_dir, filename, "template_file")
        for filename in pipeline.template_files
    )
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Pipeline prompt does not exist: {prompt_path}")
    missing_templates = [
        str(path) for path in template_paths if not path.is_file()
    ]
    if missing_templates:
        raise FileNotFoundError(
            "Pipeline templates do not exist: " + ", ".join(missing_templates)
        )
    prompt_template = prompt_path.read_text(encoding="utf-8").strip()
    if not prompt_template:
        raise RuntimeError(f"Pipeline prompt is empty: {prompt_path}")
    if (
        "{template_refs}" not in prompt_template
        and len(template_paths) != 3
    ):
        raise RuntimeError(
            "A fixed prompt without {template_refs} requires exactly "
            "three templates"
        )
    return prompt_template, template_paths


def load_stage1_assets(
    pipeline: SkinPipelineParams,
) -> tuple[str, tuple[Path, ...]]:
    settings = get_settings()
    return _load_stage1_assets(
        pipeline,
        settings.prompts_root_dir,
        settings.templates_root_dir,
    )


def size_mb(byte_count: int) -> float:
    return round(byte_count / BYTES_PER_MB, 3)


@contextmanager
def timed_step(
    step: str,
    log_id: str,
    **initial_fields,
) -> Iterator[dict]:
    """Log one JSON timing event on both success and failure."""
    fields = dict(initial_fields)
    started_at = time.perf_counter()
    try:
        yield fields
    except Exception as exc:
        fields["outcome"] = "failed"
        fields["error_type"] = type(exc).__name__
        raise
    else:
        fields["outcome"] = "succeeded"
    finally:
        payload = {
            "event": "real_to_render_step",
            "stage": STAGE,
            "step": step,
            "log_id": log_id,
            "duration_seconds": round(
                time.perf_counter() - started_at,
                3,
            ),
            **fields,
        }
        logger.info(json.dumps(payload, ensure_ascii=False))


def redis_connection() -> Redis:
    # Only the opted-in RQ child can use this connection. The client already
    # opened its own socket after fork for Job.perform(). Never pass sockets
    # between processes or cache the current job outside its context.
    job = get_current_job()
    if getattr(job, "_inline_batch", False):
        return job.connection
    return _standalone_redis()


@lru_cache(maxsize=1)
def _standalone_redis() -> Redis:
    settings = get_settings()
    return Redis.from_url(
        settings.redis_url,
        health_check_interval=20,
        socket_connect_timeout=5,
        socket_timeout=20,
        retry_on_timeout=True,
    )


@lru_cache(maxsize=None)
def provider_client(provider_model: str, node: str | None = None) -> RealToRenderProvider:
    settings = get_settings()
    endpoint = routes().endpoint(node) if node is not None else None
    return RealToRenderProvider(
        base_url=endpoint.base_url if endpoint else settings.provider_base_url,
        api_key=endpoint.api_key if endpoint else settings.provider_api_key,
        model=provider_model,
        slot=None if endpoint else getattr(settings, "image_slot", None),
        connect_timeout=settings.provider_connect_timeout,
        read_timeout=settings.provider_read_timeout,
        download_timeout=settings.image_download_timeout,
        proxy_url=settings.outbound_http_proxy,
        api_use_proxy=settings.provider_use_proxy,
        download_direct_fallback=(
            settings.image_download_direct_fallback
        ),
    )


def accepted_client(provider_model: str, state: dict[str, str]) -> RealToRenderProvider:
    # A retry/recovery job may execute on a different host from the submitter.
    node = state.get("provider_node") or routes().legacy
    if node == routes().local:
        return provider_client(provider_model)
    return provider_client(provider_model, node)


@lru_cache(maxsize=1)
def object_storage() -> ObjectStorage:
    settings = get_settings()
    s3_proxy_urls = getattr(settings, "s3_proxy_urls", None)
    return ObjectStorage(
        access_key_id=settings.aws_access_key_id,
        secret_access_key=settings.aws_secret_access_key,
        region=settings.aws_region,
        public_bucket=settings.public_bucket,
        private_bucket=settings.private_bucket,
        proxy_url=settings.outbound_http_proxy,
        proxy_urls=s3_proxy_urls,
        direct_fallback=getattr(settings, "s3_direct_fallback", True),
    )


def state_key(log_id: str) -> str:
    return f"real_to_render:state:{log_id}"


def is_task_cancelled(log_id: str) -> bool:
    try:
        return is_generation_cancelled(redis_connection(), log_id)
    except Exception as exc:
        logger.warning(
            "Failed to check cancellation state for %s: %s", log_id, exc
        )
        return False


def cancel_stage(log_id: str) -> None:
    logger.info("Skipping cancelled skin generation task group %s", log_id)
    save_state(
        log_id,
        terminal_status="cancelled",
        recovery_phase="cancelled",
        finished_at=time.time(),
    )


def _sleep_cancellable(log_id: str, seconds: float) -> bool:
    """Sleep up to `seconds` in short slices; return False if cancelled."""
    if seconds <= 0:
        return not is_task_cancelled(log_id)
    deadline = time.monotonic() + seconds
    while True:
        if is_task_cancelled(log_id):
            return False
        _extend_stage_lock()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return True
        time.sleep(min(1.0, remaining))


def report_status(log_id: str, status: str, **fields) -> None:
    settings = get_settings()
    connection = redis_connection()
    if fields.get("provider_submission_state") == "unknown":
        status = "failed"
    payload = {
        "log_id": log_id,
        "status": status,
        "stage": STAGE,
    }
    if "model_version" not in fields:
        model_version = connection.hget(state_key(log_id), "model_version")
        if isinstance(model_version, bytes):
            model_version = model_version.decode("utf-8")
        if model_version:
            payload["model_version"] = str(model_version)
    payload.update(
        {key: value for key, value in fields.items() if value is not None}
    )
    if status == "failed":
        # The existing backend refunds terminal failures in the same transaction
        # that publishes this message to the user. No backend change is needed.
        reason = (payload.get("error_msg") or UNKNOWN_ERROR_MESSAGE).strip()
        if REFUNDED_CREDITS_MESSAGE not in reason:
            reason = f"{reason} {REFUNDED_CREDITS_MESSAGE}"
        payload["error_msg"] = reason
    connection.lpush(
        settings.result_queue_key,
        json.dumps(payload, ensure_ascii=False),
    )


def save_state(log_id: str, **fields) -> None:
    settings = get_settings()
    key = state_key(log_id)
    mapping = {
        name: str(value)
        for name, value in fields.items()
        if value is not None
    }
    with redis_connection().pipeline(transaction=True) as pipe:
        if mapping:
            pipe.hset(key, mapping=mapping)
        pipe.expire(key, settings.state_ttl)
        pipe.execute()


# A response may arrive after cancellation or a change of owner.
# Check those conditions and persist progress in a single Redis round trip.
_PERSIST_POLL = """
local state = KEYS[1]
if ARGV[1] ~= '' and redis.call('get', KEYS[3]) ~= ARGV[1] then return -1 end
local fields = redis.call('hmget', state, 'provider_task_id', 'terminal_status',
                         'intermediate_key', 'submission_state')
if fields[1] ~= ARGV[2] or (fields[2] or '') ~= '' or (fields[3] or '') ~= ''
   or fields[4] == 'retry_pending' then return -1 end
if redis.call('exists', KEYS[2]) == 1 then return 0 end
redis.call('hset', state, unpack(ARGV, 4))
redis.call('expire', state, ARGV[3])
return 1
"""


def _persist_poll(log_id: str, provider_task_id: str, **fields) -> bool:
    """Persist one poll only if this attempt still owns the task."""
    lock = _active_stage_lock.get()
    updates = [item for k, v in fields.items() if v is not None for item in (k, str(v))]
    action = redis_connection().eval(
        _PERSIST_POLL, 3, state_key(log_id), generation_cancellation_key(log_id),
        stage_task_lock_key(log_id), lock.local.token if lock is not None else "",
        provider_task_id, get_settings().state_ttl, *updates,
    )
    if action == 0:
        cancel_stage(log_id)
    elif action == -1:
        logger.warning("Discarded superseded provider response for %s", log_id)
    return action == 1


def load_state(log_id: str) -> dict[str, str]:
    raw = redis_connection().hgetall(state_key(log_id))
    return {
        (
            key.decode("utf-8")
            if isinstance(key, bytes)
            else str(key)
        ): (
            value.decode("utf-8")
            if isinstance(value, bytes)
            else str(value)
        )
        for key, value in raw.items()
    }


def resolve_task_pipeline(
    requested_model_version: str | None,
    persisted_model_version: str | None = None,
    requested_pipeline: Mapping[str, object] | None = None,
    persisted_pipeline_json: str | None = None,
) -> tuple[str, SkinPipelineParams]:
    """Validate task parameters against state without selecting a model."""
    requested_version = requested_model_version or None
    persisted_version = persisted_model_version or None
    if (
        requested_version is not None
        and persisted_version is not None
        and requested_version != persisted_version
    ):
        raise ValueError(
            "Real-to-render model version changed within one task: "
            f"task={requested_version!r}, state={persisted_version!r}"
        )
    model_version = requested_version or persisted_version
    if model_version is None:
        raise ValueError("Missing model_version for real-to-render task")

    persisted_pipeline = None
    if persisted_pipeline_json:
        try:
            persisted_pipeline = SkinPipelineParams.from_payload(
                json.loads(persisted_pipeline_json)
            )
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(
                "Invalid persisted skin pipeline parameters"
            ) from exc
    task_pipeline = (
        SkinPipelineParams.from_payload(requested_pipeline)
        if requested_pipeline is not None
        else None
    )
    if task_pipeline is not None and persisted_pipeline is not None:
        # The persisted request is authoritative during rolling upgrades. Older
        # jobs have no seed; do not reinterpret them using a new caller's seed.
        requested = task_pipeline.to_payload()
        persisted = persisted_pipeline.to_payload()
        if task_pipeline.seed is None or persisted_pipeline.seed is None:
            requested.pop("seed", None)
            persisted.pop("seed", None)
        if requested != persisted:
            raise ValueError("Skin pipeline parameters changed within one task")
        task_pipeline = persisted_pipeline
    pipeline = task_pipeline or persisted_pipeline
    if pipeline is None:
        raise ValueError("Missing skin pipeline parameters")
    return model_version, pipeline


def report_model_error(
    log_id: str,
    error: ValueError,
    model_version: str | None,
) -> None:
    logger.error("Model pipeline error for %s: %s", log_id, error)
    report_status(
        log_id,
        "failed",
        model_version=(
            model_version if model_version else None
        ),
        error_origin="model_pipeline_error",
        error_msg=UNKNOWN_ERROR_MESSAGE,
    )


def queue_name(prefix: str, base: str) -> str:
    if prefix not in ("", "high_"):
        raise ValueError(f"Unsupported queue prefix: {prefix!r}")
    return f"{prefix}{base}"


def schedule_poll(
    log_id: str,
    is_public: bool,
    provider_task_id: str,
    submitted_at: float,
    queue_prefix: str,
    poll_number: int,
    model_version: str,
    pipeline: SkinPipelineParams,
    delay_seconds: int | None = None,
) -> Job:
    settings = get_settings()
    job_id = f"real_to_render_poll_{log_id}_{poll_number}"
    queue_prefix = effective_queue_prefix(redis_connection(), log_id, queue_prefix)
    try:
        return Job.fetch(job_id, connection=redis_connection())
    except NoSuchJobError:
        pass

    queue = Queue(
        queue_name(queue_prefix, "queue_real_to_render"),
        connection=redis_connection(),
    )
    retry_intervals = list(
        getattr(
            settings,
            "recovery_retry_intervals",
            (2, 5, 15, 30, 60),
        )
    )
    job_timeout = getattr(settings, "group_job_timeout", settings.job_timeout)
    return queue.enqueue_in(
        timedelta(
            seconds=(
                delay_seconds
                if delay_seconds is not None
                else settings.poll_interval
            )
        ),
        "tasks.poll_real_to_render",
        args=(
            log_id,
            is_public,
            provider_task_id,
            submitted_at,
            queue_prefix,
            poll_number,
            model_version,
            pipeline.to_payload(),
        ),
        job_id=job_id,
        job_timeout=job_timeout,
        retry=Retry(
            max=getattr(settings, "poll_job_retry_max", 5),
            interval=retry_intervals,
        ),
        on_failure=Callback(
            "tasks.real_to_render_job_failure",
            timeout=20,
        ),
        on_stopped=Callback(
            "tasks.real_to_render_job_stopped",
            timeout=20,
        ),
        result_ttl=60,
        failure_ttl=86400,
    )


def fail_stage(
    log_id: str,
    error: Exception | str,
    provider_task_id: str | None = None,
    failure_reason: str | None = None,
) -> None:
    logger.error("Stage-1 failure for %s (%s): %s", log_id, failure_reason, error)
    if failure_reason == "violation":
        message = VIOLATION_ERROR_MESSAGE
    elif failure_reason == "generate_failed":
        message = "Image generation failed (generate failed)."
    elif failure_reason == "invalid_shape":
        message = "The generated image did not pass the background validation."
    elif is_network_error(error):
        message = "A network error prevented the request from completing."
    elif failure_reason == "provider_hard_timeout":
        message = "Image generation timed out."
    else:
        message = UNKNOWN_ERROR_MESSAGE
    save_state(
        log_id,
        terminal_status="failed",
        provider_task_id=provider_task_id,
        failure_reason=failure_reason,
        error=message,
        finished_at=time.time(),
    )
    report_status(
        log_id,
        "failed",
        # Handoff failures happen after pending_skin; use the backend's existing
        # second-stage failure contract so it can refund this terminal failure.
        stage="render_to_uv" if failure_reason == "enqueue_render_to_uv" else STAGE,
        provider_task_id=provider_task_id,
        failure_reason=failure_reason,
        error_msg=message,
    )


def _state_int(state: dict[str, str], key: str, default: int = 0) -> int:
    try:
        return int(state.get(key) or default)
    except (TypeError, ValueError):
        return default


def schedule_saved_retry(
    log_id: str,
    is_public: bool,
    provider_task_id: str,
    submitted_at: float,
    queue_prefix: str,
    state: dict[str, str],
    pipeline: SkinPipelineParams,
) -> Job:
    """Repair an enqueue interrupted after the retry budget was persisted."""
    return schedule_poll(
        log_id=log_id,
        is_public=is_public,
        provider_task_id=state.get("provider_task_id", provider_task_id),
        submitted_at=float(state.get("submitted_at") or submitted_at),
        queue_prefix=queue_prefix,
        poll_number=_state_int(state, "retry_poll_number"),
        model_version=state.get("model_version"),
        pipeline=pipeline,
        delay_seconds=max(0, int(float(state.get("next_retry_at") or 0) - time.time())),
    )


def _record_stage_retry(
    *,
    log_id: str,
    provider_task_id: str,
    poll_number: int,
    phase: str,
    error: Exception | str,
    state: dict[str, str] | None = None,
    backend_status: str = "processing",
    image_to_skin_edited_result: str | None = None,
    restart_provider: bool = False,
    failure_reason: str | None = None,
) -> tuple[int | None, dict[str, str]]:
    """Consume one retry from the shared 3-retry budget and persist backoff.

    Returns `(delay_seconds, updated_state)` when another attempt should run,
    or `(None, state)` after reporting terminal failure.
    """
    settings = get_settings()
    state = dict(state or load_state(log_id))
    retry_count = _state_int(state, "retry_count")
    if (
        (not restart_provider and not is_network_error(error))
        or retry_count >= MAX_AUTOMATIC_RETRIES
        or (restart_provider and not state.get("source"))
    ):
        fail_stage(
            log_id,
            error,
            provider_task_id=provider_task_id,
            failure_reason=failure_reason or phase,
        )
        return None, state
    retry_count += 1
    attempt_key = f"{phase}_attempts"
    attempt = _state_int(state, attempt_key) + 1
    intervals = getattr(
        settings,
        "recovery_retry_intervals",
        (2, 5, 15, 30, 60),
    )
    delay = intervals[min(retry_count - 1, len(intervals) - 1)]
    message = str(error)
    next_poll_number = max(poll_number, _state_int(state, "poll_number")) + 1
    reset_fields: dict[str, object] = {}
    if restart_provider:
        # A new generation must never reuse a rejected image or its URL/deadline.
        reset_fields = dict(
            submission_state="retry_pending",
            provider_node="",
            provider_task_id="",
            provider_status="",
            result_url="",
            result_deadline="",
            result_url_obtained_at="",
            intermediate_key="",
            intermediate_sha256="",
            soft_timeout_at="",
            progress=0,
        )
        provider_task_id = ""
    next_retry_at = time.time() + delay
    updates = dict(
        recovery_phase=phase,
        retry_count=retry_count,
        retry_poll_number=next_poll_number,
        **reset_fields,
        **{
            attempt_key: attempt,
            "last_error": message,
            "last_error_type": type(error).__name__,
            "next_retry_at": next_retry_at,
        },
    )
    save_state(log_id, **updates)
    for k, v in updates.items():
        state[k] = str(v)
    report_status(
        log_id,
        backend_status,
        provider_task_id=provider_task_id,
        image_to_skin_edited_result=image_to_skin_edited_result,
        retrying=True,
        error_origin=phase,
        retry_attempt=retry_count,
        next_retry_seconds=delay,
        error_msg="",
        provider_submission_state="not_started" if restart_provider else "accepted",
    )
    return delay, state


def schedule_stage_recovery(
    *,
    log_id: str,
    is_public: bool,
    provider_task_id: str,
    submitted_at: float,
    queue_prefix: str,
    poll_number: int,
    phase: str,
    error: Exception | str,
    pipeline: SkinPipelineParams,
    state: dict[str, str] | None = None,
    backend_status: str = "processing",
    image_to_skin_edited_result: str | None = None,
    restart_provider: bool = False,
    failure_reason: str | None = None,
) -> Job | None:
    """Persist a retry and schedule an RQ continuation job (used by failure callbacks)."""
    delay, updated_state = _record_stage_retry(
        log_id=log_id,
        provider_task_id=provider_task_id,
        poll_number=poll_number,
        phase=phase,
        error=error,
        state=state,
        backend_status=backend_status,
        image_to_skin_edited_result=image_to_skin_edited_result,
        restart_provider=restart_provider,
        failure_reason=failure_reason,
    )
    if delay is None:
        return None
    return schedule_poll(
        log_id=log_id,
        is_public=is_public,
        provider_task_id="" if restart_provider else provider_task_id,
        submitted_at=submitted_at,
        queue_prefix=queue_prefix,
        poll_number=_state_int(updated_state, "retry_poll_number"),
        model_version=updated_state.get("model_version"),
        pipeline=pipeline,
        delay_seconds=delay,
    )


def _handle_provider_failure_in_group(
    status: ProviderStatus,
    *,
    log_id: str,
    poll_number: int,
    state: dict[str, str],
) -> tuple[int | None, dict[str, str]]:
    if status.status == "failed" and (status.error or "").strip().lower() == "generate failed":
        return _record_stage_retry(
            log_id=log_id,
            provider_task_id=status.task_id,
            poll_number=poll_number,
            phase="provider_generation",
            error=status.error,
            state=state,
            restart_provider=True,
            failure_reason="generate_failed",
        )
    fail_stage(
        log_id,
        VIOLATION_ERROR_MESSAGE if status.status == "violation" else (
            status.error or status.failure_reason or "Provider failed"
        ),
        provider_task_id=status.task_id,
        failure_reason="violation" if status.status == "violation" else (
            status.failure_reason or "unknown"
        ),
    )
    return None, state


def real_to_render_job_failure(
    job: Job,
    connection: Redis,
    exception_type,
    exception_value,
    traceback_value,
) -> None:
    """RQ callback for hard timeout/stopped jobs that bypass task try/except."""
    del connection, exception_type, traceback_value
    log_id = job.args[0] if job.args else None
    if not log_id:
        return
    raw_task_id = redis_connection().hget(
        state_key(log_id),
        "provider_task_id",
    )
    provider_task_id = (
        raw_task_id.decode("utf-8")
        if isinstance(raw_task_id, bytes)
        else raw_task_id
    )
    state = load_state(log_id)
    if state.get("terminal_status") in TERMINAL_GROUP_STATUSES:
        return
    if state.get("intermediate_key") and (
        state.get("recovery_phase") in {"waiting_render_to_uv", "complete"}
        or state.get("terminal_status") == "handed_off"
    ):
        # Stage 2 already owns reporting success/failure; never fail or refund
        # just because the stage-1 group waiter was interrupted.
        logger.warning(
            "Stage-1 group job for %s stopped after stage-2 handoff; leaving render_to_uv intact",
            log_id,
        )
        return
    if (
        state.get("intermediate_key")
        and state.get("recovery_phase") in {"inline_uv", "handoff_pending"}
        and getattr(get_settings(), "inline_uv", False)
    ):
        # Interrupted inline work is recoverable from the committed PNG. RQ
        # infrastructure retries take precedence over a second continuation.
        if getattr(job, "retries_left", 0):
            return
        _, pipeline = resolve_task_pipeline(
            None, state.get("model_version"), None, state.get("pipeline_json"),
        )
        schedule_poll(
            log_id, bool(job.args[1]), provider_task_id or "",
            float(state.get("submitted_at") or time.time()),
            job.args[4] if len(job.args) > 4 else "",
            max(_state_int(state, "poll_number") + 1, int(time.time())),
            state["model_version"], pipeline, delay_seconds=2,
        )
        return
    if _state_int(state, "retry_poll_number") > _state_int(state, "poll_number"):
        _, pipeline = resolve_task_pipeline(
            None, state.get("model_version"), None, state.get("pipeline_json"),
        )
        schedule_saved_retry(
            log_id, bool(job.args[1]), provider_task_id or "",
            time.time(), job.args[4] if len(job.args) > 4 else "",
            state, pipeline,
        )
        return
    if job.func_name == "tasks.poll_real_to_render" and len(job.args) > 5:
        if int(job.args[5]) < _state_int(state, "retry_poll_number"):
            return
        if state.get("provider_task_id") and job.args[2] != state["provider_task_id"]:
            return
    if getattr(job, "retries_left", 0):
        # RQ invokes failure callbacks before scheduling its infrastructure retry.
        return
    if job.func_name in {
        "tasks.submit_real_to_render",
        "tasks.resume_real_to_render",
    }:
        queue_prefix = job.args[4] if len(job.args) > 4 else ""
        model_version_idx = 5 if job.func_name == "tasks.submit_real_to_render" else 6
        pipeline_idx = 6 if job.func_name == "tasks.submit_real_to_render" else 7
        model_version = (
            job.args[model_version_idx]
            if len(job.args) > model_version_idx
            else state.get("model_version")
        )
        if provider_task_id:
            try:
                model_version, pipeline = resolve_task_pipeline(
                    model_version,
                    state.get("model_version"),
                    job.args[pipeline_idx] if len(job.args) > pipeline_idx else None,
                    state.get("pipeline_json"),
                )
            except ValueError as exc:
                fail_stage(
                    log_id,
                    exc,
                    provider_task_id=provider_task_id,
                    failure_reason="pipeline_parameters_error",
                )
                return
            submitted_at = float(
                state.get("submitted_at") or time.time()
            )
            schedule_poll(
                log_id=log_id,
                is_public=bool(job.args[1]),
                provider_task_id=provider_task_id,
                submitted_at=submitted_at,
                queue_prefix=queue_prefix,
                poll_number=max(
                    _state_int(state, "poll_number") + 1,
                    int(time.time()),
                ),
                model_version=model_version,
                pipeline=pipeline,
            )
            report_status(
                log_id,
                "processing",
                provider_task_id=provider_task_id,
                provider_submission_state="accepted",
                retrying=True,
                error_origin="submit_job_interrupted",
            )
            return
        if state.get("submission_state") in {"in_flight", "unknown"}:
            save_state(
                log_id,
                submission_state="unknown",
                recovery_phase="submit_unknown",
                last_error=str(exception_value or "Submission interrupted"),
            )
            report_status(
                log_id,
                "failed",
                provider_submission_state="unknown",
                retrying=False,
                requires_reconciliation=True,
                error_origin="provider_submit_api",
                error_msg=UNKNOWN_ERROR_MESSAGE,
            )
            return
    fail_stage(
        log_id,
        exception_value or "Stage-1 RQ job stopped",
        provider_task_id=provider_task_id,
        failure_reason="worker_stopped",
    )


def real_to_render_job_stopped(job: Job, connection: Redis) -> None:
    real_to_render_job_failure(
        job,
        connection,
        None,
        "Stage-1 RQ job stopped",
        None,
    )


def enqueue_render_to_uv_once(
    log_id: str,
    is_public: bool,
    intermediate_key: str,
    queue_prefix: str,
    model_version: str,
    dense_uv_checkpoint_file: str,
    DMR_mappings_dir: str,
) -> Job:
    settings = get_settings()
    connection = redis_connection()
    queue_prefix = effective_queue_prefix(connection, log_id, queue_prefix)
    job_id = make_render_to_uv_job_id(log_id)
    try:
        return Job.fetch(job_id, connection=connection)
    except NoSuchJobError:
        pass

    try:
        clear_render_to_uv_done(connection, log_id)
    except Exception as exc:
        logger.debug("Failed to clear stale render_to_uv done marker for %s: %s", log_id, exc)

    stage2_base = getattr(settings, "stage2_queue_base", DEFAULT_STAGE2_QUEUE_BASE)
    queue = Queue(
        queue_name(queue_prefix, stage2_base),
        connection=connection,
    )
    return queue.enqueue(
        settings.render_to_uv_task,
        args=(
            log_id,
            is_public,
            intermediate_key,
            "image/png",
            model_version,
            dense_uv_checkpoint_file,
            DMR_mappings_dir,
        ),
        job_id=job_id,
        job_timeout=settings.render_to_uv_job_timeout,
        retry=Retry(
            max=settings.render_to_uv_retry_max,
            interval=list(settings.render_to_uv_retry_intervals),
        ),
        result_ttl=60,
        failure_ttl=86400,
    )


def wait_for_render_to_uv(log_id: str) -> str:
    """Block the current task group until stage-2 UV parsing finishes.

    Returns the terminal reason (`done:success`, `done:failed`, `done:cancelled`,
    `job_finished`, `job_failed`, `job_canceled`, `job_stopped`, `job_missing`,
    `cancelled`, `started_stale`, or `wait_timeout`).
    """
    settings = get_settings()
    wait_timeout = getattr(settings, "stage2_wait_timeout", 1800)
    poll_interval = getattr(settings, "stage2_poll_interval", 1.0)
    stage2_queue_base = getattr(
        settings, "stage2_queue_base", DEFAULT_STAGE2_QUEUE_BASE
    )
    deadline = time.monotonic() + wait_timeout
    stale_started_checks = 0

    while True:
        _extend_stage_lock()
        try:
            done, reason = check_render_to_uv_status(
                redis_connection(),
                log_id,
                stage2_queue_base=stage2_queue_base,
            )
        except RedisError as exc:
            logger.warning(
                "Transient Redis error checking stage-2 status for %s: %s",
                log_id,
                exc,
            )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.warning(
                    "Timed out waiting for stage-2 render_to_uv for %s after %ss; leaving stage-2 intact",
                    log_id,
                    wait_timeout,
                )
                return "wait_timeout"
            time.sleep(min(poll_interval, remaining))
            continue

        if done:
            if reason == "started_stale":
                stale_started_checks += 1
                if stale_started_checks < 2:
                    remaining = deadline - time.monotonic()
                    if remaining > 0:
                        time.sleep(min(poll_interval, remaining))
                        continue
            return reason

        stale_started_checks = 0
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            logger.warning(
                "Timed out waiting for stage-2 render_to_uv for %s after %ss; leaving stage-2 intact",
                log_id,
                wait_timeout,
            )
            return "wait_timeout"
        time.sleep(min(poll_interval, remaining))


# This script is exclusively for the first attempt of a new inline job.
# Existing, cancelled and resumed jobs retain the full reconciliation path.
# A lost response is safe: the initial status is emitted at most once.
_INIT_FRESH = """
if redis.call('get', KEYS[1]) ~= ARGV[1] then return -1 end
if redis.call('exists', KEYS[5]) ~= 0 then return -1 end
if redis.call('exists', KEYS[2], KEYS[3]) ~= 0 then return 0 end
redis.call('hset', KEYS[2], 'model_version', ARGV[3], 'pipeline_json', ARGV[4],
           'source', ARGV[5], 'content_type', ARGV[6])
redis.call('expire', KEYS[2], ARGV[2])
redis.call('lpush', KEYS[4], ARGV[7])
return 1
"""

_MARK_SUBMIT = """
if redis.call('get', KEYS[1]) ~= ARGV[1] then return -1 end
if redis.call('exists', KEYS[5]) ~= 0 then return -1 end
if redis.call('exists', KEYS[3]) ~= 0 then return 0 end
local vals=redis.call('hmget', KEYS[2], 'model_version','pipeline_json','terminal_status',
                      'provider_task_id','intermediate_key','submission_state')
if vals[1] ~= ARGV[3] or vals[2] ~= ARGV[4] or vals[3] or vals[4] or vals[5] then return -1 end
if vals[6] and not (vals[6]=='in_flight' and redis.call('hget',KEYS[2],'submission_started_at')==ARGV[7]) then return -1 end
if not vals[6] then
    redis.call('hset', KEYS[2], 'submission_state', 'in_flight', 'provider_node', ARGV[5],
               'submission_started_at', ARGV[7])
    if ARGV[6] ~= '' then redis.call('hset', KEYS[2], 'provider_slot', ARGV[6]) end
    redis.call('expire', KEYS[2], ARGV[2])
    redis.call('lpush', KEYS[4], ARGV[8])
end
return 1
"""


def _fresh_transition(log_id, script, version, payload, *args):
    settings = get_settings()
    lock = _active_stage_lock.get()
    if lock is None or not lock.local.token:
        raise RuntimeError("Missing task lock")
    message = dict(log_id=log_id, status="processing", stage=STAGE, model_version=version)
    if script == _MARK_SUBMIT:
        message["provider_submission_state"] = "in_flight"
    return redis_connection().eval(
        script, 5, stage_task_lock_key(log_id), state_key(log_id),
        generation_cancellation_key(log_id), settings.result_queue_key,
        render_to_uv_done_key(log_id), lock.local.token, settings.state_ttl,
        version, payload, *args, json.dumps(message, ensure_ascii=False),
    )


def _submit_provider_attempt(
    *,
    log_id: str,
    is_public: bool,
    source: str,
    content_type: str,
    pipeline: SkinPipelineParams,
    state: dict[str, str],
    fresh: bool = False,
) -> tuple[str | None, float, int | None, dict[str, str]]:
    """Run one Stage-1 submit attempt.

    Returns `(provider_task_id, submitted_at, retry_delay, updated_state)`.
    If `provider_task_id` is None and `retry_delay` is None, the task group has
    reached a terminal state (failed or cancelled) and must exit.
    """
    if not fresh and is_task_cancelled(log_id):
        cancel_stage(log_id)
        return None, 0.0, None, state

    if state.get("submission_state") in {"in_flight", "unknown"}:
        save_state(
            log_id,
            submission_state="unknown",
            recovery_phase="submit_unknown",
        )
        report_status(
            log_id,
            "failed",
            provider_submission_state="unknown",
            retrying=False,
            requires_reconciliation=True,
            error_origin="provider_submit_api",
            error_msg=UNKNOWN_ERROR_MESSAGE,
        )
        logger.error(
            "Refusing to resubmit uncertain provider request for %s",
            log_id,
        )
        return None, 0.0, None, state

    if not fresh:
        report_status(log_id, "processing", model_version=state.get("model_version"))
    try:
        with timed_step(
            "s3_download",
            log_id,
            storage_scope="public" if is_public else "private",
        ) as timing:
            storage = object_storage()
            source_content = storage.download(source, is_public)
            timing["size_mb"] = size_mb(len(source_content))
            if getattr(storage, "last_route", None):
                timing["s3_route"] = storage.last_route

        with timed_step(
            "prepare_api_request",
            log_id,
            template_count=len(pipeline.template_files),
        ) as timing:
            prompt_template, template_paths = load_stage1_assets(pipeline)
            references = [
                image_data_url(source_content, content_type),
                *template_data_urls(template_paths),
            ]
            template_refs = "".join(
                f"[图{index}]"
                for index in range(2, len(template_paths) + 2)
            )
            prompt = prompt_template.format(
                template_refs=template_refs
            )
            timing["image_count"] = len(references)
    except Exception as exc:
        traceback.print_exc()
        if is_network_error(exc):
            delay, updated_state = _record_stage_retry(
                log_id=log_id,
                provider_task_id="",
                poll_number=_state_int(state, "poll_number"),
                phase="source_download",
                error=exc,
                state=state,
                restart_provider=True,
            )
            return None, 0.0, delay, updated_state
        fail_stage(log_id, exc)
        return None, 0.0, None, state

    if fresh:
        slot = get_settings().image_slot
        allowed = _fresh_transition(
            log_id, _MARK_SUBMIT, state["model_version"], state["pipeline_json"],
            routes().local, "" if slot is None else slot, str(time.time()),
        )
        if allowed != 1:
            if allowed == 0:
                cancel_stage(log_id)
            return None, 0.0, None, state
    else:
        if is_task_cancelled(log_id):
            cancel_stage(log_id)
            return None, 0.0, None, state

        save_state(
            log_id,
            submission_state="in_flight",
            provider_node=routes().local,
            provider_slot=getattr(get_settings(), "image_slot", None),
            submission_started_at=time.time(),
        )
        report_status(
            log_id,
            "processing",
            provider_submission_state="in_flight",
            model_version=state.get("model_version"),
        )
    try:
        with timed_step("provider_submit_api", log_id) as timing:
            extra = {}
            if getattr(get_settings(), "inline_uv", False):
                # A submit timeout may have reached the local service. Only a
                # confirmed generation/shape failure warrants a fresh attempt.
                attempt = (_state_int(state, "provider_generation_attempts") +
                           _state_int(state, "validate_shape_attempts"))
                extra["idempotency_key"] = hashlib.sha256(
                    f"render:{log_id}:{attempt}".encode()
                ).hexdigest()
                timing["image_slot"] = getattr(get_settings(), "image_slot", None)
            provider_task_id = provider_client(
                pipeline.provider_model
            ).submit(
                images=references,
                prompt=prompt,
                aspect_ratio=pipeline.aspect_ratio,
                image_size=pipeline.image_size,
                **extra,
                **({"seed": pipeline.seed} if pipeline.seed is not None else {}),
            )
            timing["provider_task_id"] = provider_task_id
    except ProviderTaskFailure as exc:
        delay, updated_state = _handle_provider_failure_in_group(
            exc.status,
            log_id=log_id,
            poll_number=_state_int(state, "poll_number"),
            state=state,
        )
        return None, 0.0, delay, updated_state
    except Exception as exc:
        delay, updated_state = _record_stage_retry(
            log_id=log_id,
            provider_task_id="",
            poll_number=_state_int(state, "poll_number"),
            phase="provider_submit_api",
            error=exc,
            state=state,
            restart_provider=is_network_error(exc),
        )
        return None, 0.0, delay, updated_state

    submitted_at = time.time()
    poll_number = _state_int(state, "poll_number")
    save_state(
        log_id,
        submission_state="accepted",
        provider_node=routes().local,
        provider_task_id=provider_task_id,
        submitted_at=submitted_at,
        provider_status="running",
        progress=0,
        poll_number=poll_number,
    )
    updated_state = {
        **state,
        "submission_state": "accepted",
        "provider_node": routes().local,
        "provider_task_id": provider_task_id,
        "submitted_at": str(submitted_at),
        "provider_status": "running",
        "progress": "0",
        "poll_number": str(poll_number),
    }
    report_status(
        log_id,
        "processing",
        provider_task_id=provider_task_id,
        provider_submission_state="accepted",
        model_version=state.get("model_version"),
    )
    return provider_task_id, submitted_at, None, updated_state


def _run_task_group(
    *,
    log_id: str,
    is_public: bool,
    source: str,
    content_type: str,
    queue_prefix: str,
    model_version: str | None,
    pipeline_payload: Mapping[str, object] | None,
    resume_provider_task_id: str | None = None,
    resume_submitted_at: float | None = None,
) -> None:
    """Execute Stage 1 (real_to_render) and Stage 2 (render_to_uv) as one group.

    The task does not return until both stages finish (or the task fails or is
    cancelled), keeping strict end-to-end ordering and avoiding GPU contention
    between generation and UV extraction.
    """
    settings = get_settings()
    fresh = False
    job = get_current_job()
    if (getattr(job, "_inline_batch", False) and settings.inline_uv
            and job.func_name == "tasks.submit_real_to_render"
            and not resume_provider_task_id and model_version and pipeline_payload and source):
        try:
            _, candidate = resolve_task_pipeline(model_version, requested_pipeline=pipeline_payload)
        except ValueError:
            pass  # The normal path below reports invalid or inconsistent requests.
        else:
            payload = json.dumps(candidate.to_payload(), ensure_ascii=False, sort_keys=True)
            status = _fresh_transition(
                log_id, _INIT_FRESH, model_version, payload, source, content_type or "image/png",
            )
            if status < 0:
                return
            fresh = status == 1
    state = (dict(model_version=model_version, pipeline_json=payload, source=source,
                  content_type=content_type or "image/png") if fresh else load_state(log_id))
    try:
        resolved_model_version, pipeline = resolve_task_pipeline(
            model_version,
            state.get("model_version"),
            pipeline_payload,
            state.get("pipeline_json"),
        )
    except ValueError as exc:
        report_model_error(
            log_id,
            exc,
            model_version or state.get("model_version"),
        )
        return

    pipeline_json = json.dumps(
        pipeline.to_payload(), ensure_ascii=False, sort_keys=True
    )
    persisted_updates: dict[str, object] = {}
    if state.get("model_version") != resolved_model_version:
        persisted_updates["model_version"] = resolved_model_version
    if state.get("pipeline_json") != pipeline_json:
        persisted_updates["pipeline_json"] = pipeline_json
    effective_source = source or state.get("source") or ""
    effective_content_type = content_type or state.get("content_type") or "image/png"
    if effective_source and state.get("source") != effective_source:
        persisted_updates["source"] = effective_source
    if effective_content_type and state.get("content_type") != effective_content_type:
        persisted_updates["content_type"] = effective_content_type
    if persisted_updates:
        save_state(log_id, **persisted_updates)
        for key, value in persisted_updates.items():
            state[key] = str(value)

    if state.get("terminal_status") in TERMINAL_GROUP_STATUSES:
        logger.info(
            "Skipping task group for %s: terminal_status=%s",
            log_id,
            state.get("terminal_status"),
        )
        return

    if resume_provider_task_id and not state.get("provider_task_id") and state.get("submission_state") != "retry_pending":
        if state.get("submitted_at"):
            submitted_at = float(state["submitted_at"])
        elif resume_submitted_at is not None:
            submitted_at = float(resume_submitted_at)
        else:
            submitted_at = time.time()
        save_state(
            log_id,
            submission_state="accepted",
            provider_task_id=resume_provider_task_id,
            submitted_at=submitted_at,
        )
        state["submission_state"] = "accepted"
        state["provider_task_id"] = resume_provider_task_id
        state["submitted_at"] = str(submitted_at)

    # --- Stage 1: real_to_render (submit -> poll -> download -> validate -> upload) ---
    intermediate_key = state.get("intermediate_key") or ""
    normalized_png = None
    fast_poll = settings.poll_interval == 1
    next_poll_at = None
    previous_poll = None
    while not intermediate_key:
        first_attempt = fresh
        fresh = False
        if first_attempt:
            _extend_stage_lock()
        elif next_poll_at is None:
            if is_task_cancelled(log_id):
                cancel_stage(log_id)
                return
            _extend_stage_lock()
            state = load_state(log_id)
        else:
            # The previous atomic progress update checked cancellation and
            # ownership. Count its round trip against the polling interval.
            _extend_stage_lock()
            time.sleep(max(0.0, next_poll_at - time.monotonic()))
            next_poll_at = None
        if state.get("terminal_status") in TERMINAL_GROUP_STATUSES:
            return
        if state.get("intermediate_key"):
            intermediate_key = state["intermediate_key"]
            break

        provider_task_id = state.get("provider_task_id") or ""
        if not provider_task_id or state.get("submission_state") == "retry_pending":
            next_retry_at_raw = state.get("next_retry_at")
            if state.get("submission_state") == "retry_pending" and next_retry_at_raw:
                remaining_retry = float(next_retry_at_raw) - time.time()
                if remaining_retry > 0:
                    if not _sleep_cancellable(log_id, remaining_retry):
                        cancel_stage(log_id)
                        return
                save_state(log_id, next_retry_at="")
                state["next_retry_at"] = ""
            provider_task_id, submitted_at, retry_delay, state = _submit_provider_attempt(
                log_id=log_id,
                is_public=is_public,
                source=effective_source,
                content_type=effective_content_type,
                pipeline=pipeline,
                state=state,
                fresh=first_attempt,
            )
            if not provider_task_id:
                if retry_delay is None:
                    return
                if not _sleep_cancellable(log_id, retry_delay):
                    cancel_stage(log_id)
                    return
                save_state(log_id, next_retry_at="")
                continue

            if fast_poll:
                if is_task_cancelled(log_id):
                    cancel_stage(log_id)
                    return
                time.sleep(max(0.0, submitted_at + settings.poll_interval - time.time()))
            elif not _sleep_cancellable(log_id, settings.poll_interval):
                cancel_stage(log_id)
                return
        else:
            if state.get("submitted_at"):
                submitted_at = float(state["submitted_at"])
            elif resume_submitted_at is not None:
                submitted_at = float(resume_submitted_at)
            else:
                submitted_at = time.time()

        poll_number = _state_int(state, "poll_number") + 1
        if not fast_poll:
            save_state(log_id, poll_number=poll_number)
        state["poll_number"] = str(poll_number)

        result_url = (
            state.get("result_url")
            if state.get("provider_status") == "succeeded"
            else None
        )
        if not result_url:
            poll_started = time.monotonic()
            try:
                with timed_step(
                    "provider_status_api",
                    log_id,
                    provider_task_id=provider_task_id,
                    poll_number=poll_number,
                ) as timing:
                    status = accepted_client(
                        pipeline.provider_model, state
                    ).get_status(provider_task_id)
                    timing["observed_at"] = round(time.time(), 3)
                    if previous_poll is not None and previous_poll[0] == provider_task_id:
                        timing["poll_gap_seconds"] = round(poll_started - previous_poll[1], 3)
                    previous_poll = (provider_task_id, poll_started)
                    timing["provider_status"] = status.status
                    timing["provider_progress"] = status.progress
            except Exception as exc:
                traceback.print_exc()
                if fast_poll:
                    save_state(log_id, poll_number=poll_number)
                delay, state = _record_stage_retry(
                    log_id=log_id,
                    provider_task_id=provider_task_id,
                    poll_number=poll_number,
                    phase="provider_status_api",
                    error=exc,
                    state=state,
                )
                if delay is None:
                    return
                if not _sleep_cancellable(log_id, delay):
                    cancel_stage(log_id)
                    return
                save_state(log_id, next_retry_at="")
                continue

            state["provider_status"] = status.status
            state["progress"] = str(status.progress)
            poll_fields = dict(
                provider_status=status.status,
                progress=status.progress,
                last_polled_at=time.time(),
                poll_number=poll_number,
            )
            if status.status != "succeeded":
                if fast_poll:
                    if not _persist_poll(log_id, provider_task_id, **poll_fields):
                        return
                else:
                    save_state(log_id, provider_task_id=provider_task_id, **poll_fields)

            if status.status == "running":
                elapsed = time.time() - submitted_at
                if elapsed >= settings.hard_wait:
                    fail_stage(
                        log_id,
                        (
                            "Provider still reported running after "
                            f"{settings.hard_wait} seconds"
                        ),
                        provider_task_id=provider_task_id,
                        failure_reason="provider_hard_timeout",
                    )
                    return
                delayed = elapsed >= settings.max_wait
                if state.get("recovery_phase") == "provider_status_api":
                    save_state(
                        log_id,
                        recovery_phase="provider_running",
                        last_error="",
                    )
                    state["recovery_phase"] = "provider_running"
                    report_status(
                        log_id,
                        "processing",
                        provider_task_id=provider_task_id,
                        provider_submission_state="accepted",
                    )
                if delayed and not state.get("soft_timeout_at"):
                    now_ts = time.time()
                    save_state(log_id, soft_timeout_at=now_ts)
                    state["soft_timeout_at"] = str(now_ts)
                    report_status(
                        log_id,
                        "processing",
                        provider_task_id=provider_task_id,
                        provider_submission_state="accepted",
                        provider_delayed=True,
                    )
                if fast_poll and not delayed:
                    next_poll_at = poll_started + settings.poll_interval
                    continue
                wait_seconds = (
                    settings.delayed_poll_interval
                    if delayed
                    else settings.poll_interval
                )
                if not _sleep_cancellable(log_id, wait_seconds):
                    cancel_stage(log_id)
                    return
                continue

            if status.status in TERMINAL_FAILURE_STATUSES:
                delay, state = _handle_provider_failure_in_group(
                    status,
                    log_id=log_id,
                    poll_number=poll_number,
                    state=state,
                )
                if delay is None:
                    return
                if not _sleep_cancellable(log_id, delay):
                    cancel_stage(log_id)
                    return
                save_state(log_id, next_retry_at="")
                continue

            result_url = status.result_url
            result_deadline = float(
                state.get("result_deadline")
                or (time.time() + settings.result_recovery_window)
            )
            poll_fields.update(
                progress=100,
                result_url=result_url,
                result_url_obtained_at=(
                    state.get("result_url_obtained_at") or time.time()
                ),
                result_deadline=result_deadline,
                recovery_phase="result_fetch_pending",
            )
            if fast_poll:
                if not _persist_poll(log_id, provider_task_id, **poll_fields):
                    return
            else:
                save_state(log_id, **poll_fields)
            state = load_state(log_id)

        result_deadline = float(
            state.get("result_deadline")
            or (time.time() + settings.result_recovery_window)
        )
        try:
            with timed_step(
                "provider_result_download",
                log_id,
                provider_task_id=provider_task_id,
            ) as timing:
                raw_result = accepted_client(
                    pipeline.provider_model, state
                ).download_result(result_url)
                timing["size_mb"] = size_mb(len(raw_result))
        except Exception as exc:
            traceback.print_exc()
            if time.time() >= result_deadline:
                fail_stage(
                    log_id,
                    exc,
                    provider_task_id=provider_task_id,
                    failure_reason="result_recovery_timeout",
                )
                return
            delay, state = _record_stage_retry(
                log_id=log_id,
                provider_task_id=provider_task_id,
                poll_number=poll_number,
                phase="provider_result_download",
                error=exc,
                state=state,
            )
            if delay is None:
                return
            if not _sleep_cancellable(log_id, delay):
                cancel_stage(log_id)
                return
            save_state(log_id, next_retry_at="")
            continue

        try:
            with timed_step("normalize_render", log_id) as timing:
                normalized_png, dimensions = normalize_combined_render(
                    raw_result
                )
                timing["input_size_mb"] = size_mb(len(raw_result))
                timing["output_size_mb"] = size_mb(len(normalized_png))
                timing["width"] = dimensions[0]
                timing["height"] = dimensions[1]
            with timed_step("validate_shape", log_id) as timing:
                try:
                    overlap = validate_combined_render_shape(normalized_png)
                except InvalidShapeError as exc:
                    if exc.overlap_ratio is not None:
                        timing["overlap_ratio"] = round(
                            exc.overlap_ratio,
                            6,
                        )
                    raise
                timing["overlap_ratio"] = round(overlap, 6)
        except InvalidShapeError as exc:
            traceback.print_exc()
            delay, state = _record_stage_retry(
                log_id=log_id,
                provider_task_id=provider_task_id,
                poll_number=poll_number,
                phase="validate_shape",
                error=exc,
                state=state,
                restart_provider=True,
                failure_reason="invalid_shape",
            )
            if delay is None:
                return
            if not _sleep_cancellable(log_id, delay):
                cancel_stage(log_id)
                return
            save_state(log_id, next_retry_at="")
            continue
        except Exception as exc:
            traceback.print_exc()
            delay, state = _record_stage_retry(
                log_id=log_id,
                provider_task_id=provider_task_id,
                poll_number=poll_number,
                phase="normalize_render",
                error=exc,
                state=state,
            )
            if delay is None:
                return
            if not _sleep_cancellable(log_id, delay):
                cancel_stage(log_id)
                return
            save_state(log_id, next_retry_at="")
            continue

        if is_task_cancelled(log_id):
            cancel_stage(log_id)
            return

        candidate_key = f"real_to_render_intermediate/{log_id}.png"
        try:
            with timed_step(
                "s3_upload",
                log_id,
                storage_scope="public" if is_public else "private",
                size_mb=size_mb(len(normalized_png)),
            ) as timing:
                storage = object_storage()
                storage.upload_png(
                    candidate_key,
                    normalized_png,
                    is_public,
                )
                if getattr(storage, "last_route", None):
                    timing["s3_route"] = storage.last_route
                cached_path = write_intermediate_cache(
                    getattr(settings, "local_intermediate_cache_dir", None),
                    candidate_key,
                    is_public,
                    normalized_png,
                    ttl_seconds=getattr(
                        settings, "local_intermediate_cache_ttl", 3600
                    ),
                )
                if cached_path is not None:
                    timing["local_cache_written"] = True
        except Exception as exc:
            traceback.print_exc()
            delay, state = _record_stage_retry(
                log_id=log_id,
                provider_task_id=provider_task_id,
                poll_number=poll_number,
                phase="s3_upload",
                error=exc,
                state=state,
            )
            if delay is None:
                return
            if not _sleep_cancellable(log_id, delay):
                cancel_stage(log_id)
                return
            save_state(log_id, next_retry_at="")
            continue

        intermediate_key = candidate_key
        save_state(
            log_id,
            provider_status="succeeded",
            progress=100,
            intermediate_key=intermediate_key,
            intermediate_sha256=hashlib.sha256(normalized_png).hexdigest(),
            dimensions=f"{dimensions[0]}x{dimensions[1]}",
            recovery_phase="handoff_pending",
        )
        state = load_state(log_id)

    # --- Stage 2: hand off to render_to_uv (if not already handed off) & wait ---
    provider_task_id = state.get("provider_task_id") or ""
    already_handed_off = (
        state.get("recovery_phase") in {"waiting_render_to_uv", "complete"}
        or state.get("terminal_status") == "handed_off"
    )
    if getattr(settings, "inline_uv", False) and not already_handed_off:
        from inline_uv import LocalUV, run_inline
        lock = _active_stage_lock.get()
        if lock is None or not lock.local.token:
            raise RuntimeError("Inline UV requires the active task lock")
        with timed_step("inline_uv", log_id) as timing:
            outcome = run_inline(
                settings=settings, client=LocalUV.from_environment(settings),
                db=redis_connection(), token=lock.local.token, state=state,
                log_id=log_id, is_public=is_public, model=resolved_model_version,
                pipeline=pipeline, key=intermediate_key, content=normalized_png,
                storage=object_storage(), timing=timing, renew=_extend_stage_lock,
                wait=_sleep_cancellable,
            )
            timing["stage2_outcome"] = outcome
        if outcome == "cancelled":
            cancel_stage(log_id)
        if outcome != "queued":
            return
        already_handed_off = True
    if not already_handed_off:
        if is_task_cancelled(log_id):
            cancel_stage(log_id)
            return
        try:
            existing_done = get_render_to_uv_done(redis_connection(), log_id)
        except Exception:
            existing_done = None
        if existing_done is not None:
            already_handed_off = True

    if not already_handed_off:
        report_status(
            log_id,
            "pending_skin",
            model_version=resolved_model_version,
            provider_task_id=provider_task_id,
            provider_submission_state="accepted",
            image_to_skin_edited_result=intermediate_key,
        )
        while True:
            if is_task_cancelled(log_id):
                cancel_stage(log_id)
                return
            try:
                with timed_step("enqueue_render_to_uv", log_id):
                    enqueue_render_to_uv_once(
                        log_id=log_id,
                        is_public=is_public,
                        intermediate_key=intermediate_key,
                        queue_prefix=queue_prefix,
                        model_version=resolved_model_version,
                        dense_uv_checkpoint_file=(
                            pipeline.dense_uv_checkpoint_file
                        ),
                        DMR_mappings_dir=pipeline.DMR_mappings_dir,
                    )
                break
            except Exception as exc:
                traceback.print_exc()
                delay, state = _record_stage_retry(
                    log_id=log_id,
                    provider_task_id=provider_task_id,
                    poll_number=_state_int(state, "poll_number"),
                    phase="enqueue_render_to_uv",
                    error=exc,
                    state=state,
                    backend_status="pending_skin",
                    image_to_skin_edited_result=intermediate_key,
                )
                if delay is None:
                    return
                if not _sleep_cancellable(log_id, delay):
                    cancel_stage(log_id)
                    return
                save_state(log_id, next_retry_at="")

        save_state(
            log_id,
            recovery_phase="waiting_render_to_uv",
        )

    with timed_step("wait_render_to_uv", log_id) as timing:
        stage2_outcome = wait_for_render_to_uv(log_id)
        timing["stage2_outcome"] = stage2_outcome

    if stage2_outcome != "wait_timeout":
        save_state(
            log_id,
            terminal_status="completed",
            recovery_phase="complete",
            stage2_outcome=stage2_outcome,
            finished_at=time.time(),
        )


@serialized_stage_task
def submit_real_to_render(
    log_id: str,
    is_public: bool,
    source: str,
    content_type: str = "image/png",
    queue_prefix: str = "",
    model_version: str | None = None,
    pipeline: Mapping[str, object] | None = None,
) -> None:
    """Execute Stage 1 (real_to_render) and wait for Stage 2 (render_to_uv)."""
    _run_task_group(
        log_id=log_id,
        is_public=is_public,
        source=source,
        content_type=content_type,
        queue_prefix=queue_prefix,
        model_version=model_version,
        pipeline_payload=pipeline,
    )


@serialized_stage_task
def resume_real_to_render(
    log_id: str,
    is_public: bool,
    source: str,
    content_type: str,
    queue_prefix: str,
    provider_task_id: str,
    model_version: str | None = None,
    pipeline: Mapping[str, object] | None = None,
) -> None:
    """Recover an accepted task and finish both Stage 1 and Stage 2 as one group."""
    state = load_state(log_id)
    try:
        resolved_model_version, resolved_pipeline = resolve_task_pipeline(
            model_version,
            state.get("model_version"),
            pipeline,
            state.get("pipeline_json"),
        )
    except ValueError as exc:
        report_model_error(
            log_id,
            exc,
            model_version or state.get("model_version"),
        )
        return
    if state.get("terminal_status") in TERMINAL_GROUP_STATUSES:
        return
    if state.get("submission_state") == "retry_pending":
        _run_task_group(
            log_id=log_id,
            is_public=is_public,
            source=source,
            content_type=content_type,
            queue_prefix=queue_prefix,
            model_version=resolved_model_version,
            pipeline_payload=resolved_pipeline.to_payload(),
        )
        return
    effective_provider_task_id = state.get("provider_task_id") or provider_task_id
    submitted_at = float(state.get("submitted_at") or time.time())
    save_state(
        log_id,
        source=source,
        content_type=content_type,
        submission_state="accepted",
        provider_task_id=effective_provider_task_id,
        submitted_at=submitted_at,
        model_version=resolved_model_version,
        pipeline_json=json.dumps(
            resolved_pipeline.to_payload(), ensure_ascii=False, sort_keys=True
        ),
    )
    report_status(
        log_id,
        "processing",
        provider_task_id=effective_provider_task_id,
        provider_submission_state="accepted",
        retrying=True,
        error_origin="backend_recovery",
    )
    _run_task_group(
        log_id=log_id,
        is_public=is_public,
        source=source,
        content_type=content_type,
        queue_prefix=queue_prefix,
        model_version=resolved_model_version,
        pipeline_payload=resolved_pipeline.to_payload(),
        resume_provider_task_id=effective_provider_task_id,
        resume_submitted_at=submitted_at,
    )


@serialized_stage_task
def poll_real_to_render(
    log_id: str,
    is_public: bool,
    provider_task_id: str,
    submitted_at: float,
    queue_prefix: str = "",
    poll_number: int = 1,
    model_version: str | None = None,
    pipeline: Mapping[str, object] | None = None,
) -> None:
    """Continue a legacy or callback-scheduled stage-1 job through Stage 2 completion."""
    state = load_state(log_id)
    if state.get("terminal_status") in TERMINAL_GROUP_STATUSES:
        return
    if poll_number < _state_int(state, "retry_poll_number"):
        return
    if poll_number < _state_int(state, "poll_number"):
        return
    if (
        state.get("provider_task_id")
        and provider_task_id
        and state["provider_task_id"] != provider_task_id
    ):
        # Ignore delayed jobs from a previous generation attempt.
        return
    _run_task_group(
        log_id=log_id,
        is_public=is_public,
        source=state.get("source") or "",
        content_type=state.get("content_type") or "image/png",
        queue_prefix=queue_prefix,
        model_version=model_version,
        pipeline_payload=pipeline,
        resume_provider_task_id=provider_task_id or None,
        resume_submitted_at=submitted_at,
    )
