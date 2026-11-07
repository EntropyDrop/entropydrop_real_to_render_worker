import json
import logging
import time
import traceback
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
from rq import Queue, Retry
from rq.exceptions import NoSuchJobError
from rq.job import Callback, Job

from config import get_settings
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
from queue_priority import effective_queue_prefix


STAGE = "real_to_render"
MAX_AUTOMATIC_RETRIES = 3
UNKNOWN_ERROR_MESSAGE = "The request failed for an unknown reason."
REFUNDED_CREDITS_MESSAGE = "Your credits have been refunded. Please try again."
BYTES_PER_MB = 1024 * 1024
logger = logging.getLogger("rq.job")
_active_stage_task = ContextVar("active_stage_task", default=None)


@contextmanager
def stage_task_lock(log_id: str) -> Iterator[bool]:
    """Serialize duplicate jobs so they cannot spend the same retry twice."""
    if _active_stage_task.get() == log_id:
        yield True
        return
    lock = redis_connection().lock(
        f"real_to_render:task_lock:{log_id}",
        timeout=getattr(get_settings(), "job_timeout", 320) + 60,
        blocking_timeout=0,
    )
    if not lock.acquire(blocking=False):
        yield False
        return
    token = _active_stage_task.set(log_id)
    try:
        yield True
    finally:
        _active_stage_task.reset(token)
        lock.release()


def serialized_stage_task(function):
    @wraps(function)
    def wrapped(log_id, *args, **kwargs):
        with stage_task_lock(log_id) as acquired:
            if acquired:
                return function(log_id, *args, **kwargs)
            # A recovered job may outlive its dead worker's lock. Keep it queued
            # until the lock expires instead of silently marking it finished.
            lock_lifetime = getattr(get_settings(), "job_timeout", 320) + 60
            return Retry(max=lock_lifetime // 5 + 2, interval=5)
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


@lru_cache(maxsize=1)
def redis_connection() -> Redis:
    settings = get_settings()
    return Redis.from_url(
        settings.redis_url,
        health_check_interval=20,
        socket_connect_timeout=5,
        socket_timeout=20,
        retry_on_timeout=True,
    )


@lru_cache(maxsize=None)
def provider_client(provider_model: str) -> RealToRenderProvider:
    settings = get_settings()
    return RealToRenderProvider(
        base_url=settings.provider_base_url,
        api_key=settings.provider_api_key,
        model=provider_model,
        connect_timeout=settings.provider_connect_timeout,
        read_timeout=settings.provider_read_timeout,
        download_timeout=settings.image_download_timeout,
        proxy_url=settings.outbound_http_proxy,
        api_use_proxy=settings.provider_use_proxy,
        download_direct_fallback=(
            settings.image_download_direct_fallback
        ),
    )


@lru_cache(maxsize=1)
def object_storage() -> ObjectStorage:
    settings = get_settings()
    return ObjectStorage(
        access_key_id=settings.aws_access_key_id,
        secret_access_key=settings.aws_secret_access_key,
        region=settings.aws_region,
        public_bucket=settings.public_bucket,
        private_bucket=settings.private_bucket,
        proxy_url=settings.outbound_http_proxy,
    )


def state_key(log_id: str) -> str:
    return f"real_to_render:state:{log_id}"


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
    if mapping:
        redis_connection().hset(key, mapping=mapping)
    redis_connection().expire(key, settings.state_ttl)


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
        job_timeout=settings.job_timeout,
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
    """Share a maximum of three retries across generation and network failures."""
    settings = get_settings()
    state = state or load_state(log_id)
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
        return None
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
    reset_fields = {}
    if restart_provider:
        # A new generation must never reuse a rejected image or its URL/deadline.
        reset_fields = dict(
            submission_state="retry_pending",
            provider_task_id="",
            provider_status="",
            result_url="",
            result_deadline="",
            result_url_obtained_at="",
            intermediate_key="",
            soft_timeout_at="",
            progress=0,
        )
        provider_task_id = ""
    save_state(
        log_id,
        recovery_phase=phase,
        retry_count=retry_count,
        retry_poll_number=next_poll_number,
        **reset_fields,
        **{
            attempt_key: attempt,
            "last_error": message,
            "last_error_type": type(error).__name__,
            "next_retry_at": time.time() + delay,
        },
    )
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
    return schedule_poll(
        log_id=log_id,
        is_public=is_public,
        provider_task_id=provider_task_id,
        submitted_at=submitted_at,
        queue_prefix=queue_prefix,
        poll_number=next_poll_number,
        model_version=state.get("model_version"),
        pipeline=pipeline,
        delay_seconds=delay,
    )


def handle_provider_failure(
    status: ProviderStatus,
    *,
    log_id: str,
    is_public: bool,
    submitted_at: float,
    queue_prefix: str,
    poll_number: int,
    pipeline: SkinPipelineParams,
    state: dict[str, str],
) -> None:
    if status.status == "failed" and (status.error or "").strip().lower() == "generate failed":
        schedule_stage_recovery(
            log_id=log_id,
            is_public=is_public,
            provider_task_id=status.task_id,
            submitted_at=submitted_at,
            queue_prefix=queue_prefix,
            poll_number=poll_number,
            phase="provider_generation",
            error=status.error,
            pipeline=pipeline,
            state=state,
            restart_provider=True,
            failure_reason="generate_failed",
        )
        return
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
    if state.get("terminal_status"):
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
    if job.func_name == "tasks.submit_real_to_render":
        queue_prefix = job.args[4] if len(job.args) > 4 else ""
        model_version = (
            job.args[5]
            if len(job.args) > 5
            else state.get("model_version")
        )
        if provider_task_id:
            try:
                model_version, pipeline = resolve_task_pipeline(
                    model_version,
                    state.get("model_version"),
                    job.args[6] if len(job.args) > 6 else None,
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
    """Submit an initial/bounded retry attempt, or resume an accepted task."""
    provider_task_id = None
    existing_state = {}
    try:
        settings = get_settings()

        existing_state = load_state(log_id)
        try:
            model_version, pipeline = resolve_task_pipeline(
                model_version,
                existing_state.get("model_version"),
                pipeline,
                existing_state.get("pipeline_json"),
            )
        except ValueError as exc:
            report_model_error(
                log_id,
                exc,
                model_version or existing_state.get("model_version"),
            )
            return
        pipeline_json = json.dumps(
            pipeline.to_payload(), ensure_ascii=False, sort_keys=True
        )
        if (
            existing_state.get("model_version") != model_version
            or existing_state.get("pipeline_json") != pipeline_json
        ):
            save_state(
                log_id,
                model_version=model_version,
                pipeline_json=pipeline_json,
            )

        terminal_status = existing_state.get("terminal_status")
        if terminal_status:
            logger.info(
                "Skipping resumed submission for %s: terminal_status=%s",
                log_id,
                terminal_status,
            )
            return

        save_state(log_id, source=source, content_type=content_type)
        existing_state = {
            **existing_state,
            "source": source,
            "content_type": content_type,
            "model_version": model_version,
        }

        provider_task_id = existing_state.get("provider_task_id")
        if provider_task_id:
            submitted_at = float(
                existing_state.get("submitted_at") or time.time()
            )
            next_poll_number = (
                int(existing_state.get("poll_number") or 0) + 1
            )
            report_status(
                log_id,
                "processing",
                provider_task_id=provider_task_id,
                provider_submission_state="accepted",
            )
            schedule_poll(
                log_id=log_id,
                is_public=is_public,
                provider_task_id=provider_task_id,
                submitted_at=submitted_at,
                queue_prefix=queue_prefix,
                poll_number=next_poll_number,
                model_version=model_version,
                pipeline=pipeline,
            )
            logger.warning(
                "Resumed provider polling for interrupted submission %s",
                log_id,
            )
            return

        if existing_state.get("submission_state") in {
            "in_flight",
            "unknown",
        }:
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
            return

        report_status(log_id, "processing")
        with timed_step(
            "s3_download",
            log_id,
            storage_scope="public" if is_public else "private",
        ) as timing:
            source_content = object_storage().download(source, is_public)
            timing["size_mb"] = size_mb(len(source_content))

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

        save_state(
            log_id,
            submission_state="in_flight",
            submission_started_at=time.time(),
        )
        report_status(
            log_id,
            "processing",
            provider_submission_state="in_flight",
        )
        try:
            with timed_step("provider_submit_api", log_id) as timing:
                provider_task_id = provider_client(
                    pipeline.provider_model
                ).submit(
                    images=references,
                    prompt=prompt,
                    aspect_ratio=pipeline.aspect_ratio,
                    image_size=pipeline.image_size,
                    **({"seed": pipeline.seed} if pipeline.seed is not None else {}),
                )
                timing["provider_task_id"] = provider_task_id
        except ProviderTaskFailure as exc:
            handle_provider_failure(
                exc.status,
                log_id=log_id,
                is_public=is_public,
                submitted_at=time.time(),
                queue_prefix=queue_prefix,
                poll_number=_state_int(existing_state, "poll_number"),
                pipeline=pipeline,
                state=existing_state,
            )
            return
        except Exception as exc:
            schedule_stage_recovery(
                log_id=log_id,
                is_public=is_public,
                provider_task_id="",
                submitted_at=time.time(),
                queue_prefix=queue_prefix,
                poll_number=_state_int(existing_state, "poll_number"),
                phase="provider_submit_api",
                error=exc,
                pipeline=pipeline,
                state=existing_state,
                restart_provider=is_network_error(exc),
            )
            return
        submitted_at = time.time()
        save_state(
            log_id,
            submission_state="accepted",
            provider_task_id=provider_task_id,
            submitted_at=submitted_at,
            provider_status="running",
            progress=0,
            poll_number=_state_int(existing_state, "poll_number"),
        )
        report_status(
            log_id,
            "processing",
            provider_task_id=provider_task_id,
            provider_submission_state="accepted",
        )
        schedule_poll(
            log_id=log_id,
            is_public=is_public,
            provider_task_id=provider_task_id,
            submitted_at=submitted_at,
            queue_prefix=queue_prefix,
            poll_number=_state_int(existing_state, "poll_number") + 1,
            model_version=model_version,
            pipeline=pipeline,
        )
    except Exception as exc:
        traceback.print_exc()
        if provider_task_id:
            raise
        if _state_int(load_state(log_id), "retry_count") > _state_int(existing_state, "retry_count"):
            # The callback can finish scheduling this already-counted retry.
            raise
        if is_network_error(exc) and isinstance(pipeline, SkinPipelineParams):
            schedule_stage_recovery(
                log_id=log_id,
                is_public=is_public,
                provider_task_id="",
                submitted_at=time.time(),
                queue_prefix=queue_prefix,
                poll_number=_state_int(existing_state, "poll_number"),
                phase="source_download",
                error=exc,
                pipeline=pipeline,
                state=existing_state,
                restart_provider=True,
            )
        else:
            fail_stage(log_id, exc, provider_task_id=provider_task_id)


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
    """Recover an accepted task or continue its already-scheduled retry."""
    state = load_state(log_id)
    try:
        model_version, pipeline = resolve_task_pipeline(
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
    if state.get("terminal_status"):
        return
    if state.get("submission_state") == "retry_pending":
        submit_real_to_render(
            log_id, is_public, source, content_type, queue_prefix,
            model_version, pipeline.to_payload(),
        )
        return
    provider_task_id = state.get("provider_task_id") or provider_task_id
    submitted_at = float(state.get("submitted_at") or time.time())
    poll_number = max(
        _state_int(state, "poll_number") + 1,
        int(time.time()),
    )
    save_state(
        log_id,
        source=source,
        content_type=content_type,
        submission_state="accepted",
        provider_task_id=provider_task_id,
        submitted_at=submitted_at,
        model_version=model_version,
        pipeline_json=json.dumps(
            pipeline.to_payload(), ensure_ascii=False, sort_keys=True
        ),
    )
    report_status(
        log_id,
        "processing",
        provider_task_id=provider_task_id,
        provider_submission_state="accepted",
        retrying=True,
        error_origin="backend_recovery",
    )
    schedule_poll(
        log_id=log_id,
        is_public=is_public,
        provider_task_id=provider_task_id,
        submitted_at=submitted_at,
        queue_prefix=queue_prefix,
        poll_number=poll_number,
        model_version=model_version,
        pipeline=pipeline,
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
    job_id = f"generation_{log_id}_render_to_uv"
    try:
        return Job.fetch(job_id, connection=connection)
    except NoSuchJobError:
        pass

    queue = Queue(
        queue_name(queue_prefix, "queue_render_to_uv"),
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
    """Advance the current attempt or dispatch a scheduled generation retry."""
    settings = get_settings()
    state = load_state(log_id)
    try:
        model_version, pipeline = resolve_task_pipeline(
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
    pipeline_json = json.dumps(
        pipeline.to_payload(), ensure_ascii=False, sort_keys=True
    )
    if (
        state.get("model_version") != model_version
        or state.get("pipeline_json") != pipeline_json
    ):
        save_state(
            log_id,
            model_version=model_version,
            pipeline_json=pipeline_json,
        )
        state = {
            **state,
            "model_version": model_version,
            "pipeline_json": pipeline_json,
        }
    if state.get("terminal_status"):
        return
    if poll_number < _state_int(state, "retry_poll_number"):
        if _state_int(state, "poll_number") < _state_int(state, "retry_poll_number"):
            schedule_saved_retry(
                log_id, is_public, provider_task_id, submitted_at,
                queue_prefix, state, pipeline,
            )
        return
    if poll_number < _state_int(state, "poll_number"):
        return
    if state.get("submission_state") == "retry_pending":
        save_state(log_id, poll_number=poll_number)
        submit_real_to_render(
            log_id, is_public, state["source"],
            state.get("content_type") or "image/png", queue_prefix,
            model_version, pipeline.to_payload(),
        )
        return
    if state.get("provider_task_id") and state["provider_task_id"] != provider_task_id:
        # Ignore delayed jobs from a previous generation attempt.
        return
    save_state(log_id, poll_number=poll_number)

    elapsed = time.time() - float(submitted_at)
    intermediate_key = state.get("intermediate_key")

    if not intermediate_key:
        result_url = (
            state.get("result_url")
            if state.get("provider_status") == "succeeded"
            else None
        )
        if not result_url:
            try:
                with timed_step(
                    "provider_status_api",
                    log_id,
                    provider_task_id=provider_task_id,
                    poll_number=poll_number,
                ) as timing:
                    status = provider_client(
                        pipeline.provider_model
                    ).get_status(provider_task_id)
                    timing["provider_status"] = status.status
                    timing["provider_progress"] = status.progress
            except Exception as exc:
                traceback.print_exc()
                schedule_stage_recovery(
                    log_id=log_id,
                    is_public=is_public,
                    provider_task_id=provider_task_id,
                    submitted_at=submitted_at,
                    queue_prefix=queue_prefix,
                    poll_number=poll_number,
                    phase="provider_status_api",
                    error=exc,
                    pipeline=pipeline,
                    state=state,
                )
                return

            save_state(
                log_id,
                provider_task_id=provider_task_id,
                provider_status=status.status,
                progress=status.progress,
                last_polled_at=time.time(),
                poll_number=poll_number,
            )

            if status.status == "running":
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
                    report_status(
                        log_id,
                        "processing",
                        provider_task_id=provider_task_id,
                        provider_submission_state="accepted",
                    )
                if delayed and not state.get("soft_timeout_at"):
                    save_state(log_id, soft_timeout_at=time.time())
                    report_status(
                        log_id,
                        "processing",
                        provider_task_id=provider_task_id,
                        provider_submission_state="accepted",
                        provider_delayed=True,
                    )
                schedule_poll(
                    log_id=log_id,
                    is_public=is_public,
                    provider_task_id=provider_task_id,
                    submitted_at=submitted_at,
                    queue_prefix=queue_prefix,
                    poll_number=poll_number + 1,
                    model_version=model_version,
                    pipeline=pipeline,
                    delay_seconds=(
                        settings.delayed_poll_interval
                        if delayed
                        else settings.poll_interval
                    ),
                )
                return

            if status.status in TERMINAL_FAILURE_STATUSES:
                handle_provider_failure(
                    status,
                    log_id=log_id,
                    is_public=is_public,
                    submitted_at=submitted_at,
                    queue_prefix=queue_prefix,
                    poll_number=poll_number,
                    pipeline=pipeline,
                    state=state,
                )
                return

            result_url = status.result_url
            result_deadline = float(
                state.get("result_deadline")
                or (time.time() + settings.result_recovery_window)
            )
            save_state(
                log_id,
                provider_status="succeeded",
                progress=100,
                result_url=result_url,
                result_url_obtained_at=(
                    state.get("result_url_obtained_at") or time.time()
                ),
                result_deadline=result_deadline,
                recovery_phase="result_fetch_pending",
            )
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
                raw_result = provider_client(
                    pipeline.provider_model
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
            schedule_stage_recovery(
                log_id=log_id,
                is_public=is_public,
                provider_task_id=provider_task_id,
                submitted_at=submitted_at,
                queue_prefix=queue_prefix,
                poll_number=poll_number,
                phase="provider_result_download",
                error=exc,
                pipeline=pipeline,
                state=state,
            )
            return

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
            schedule_stage_recovery(
                log_id=log_id,
                is_public=is_public,
                provider_task_id=provider_task_id,
                submitted_at=submitted_at,
                queue_prefix=queue_prefix,
                poll_number=poll_number,
                phase="validate_shape",
                error=exc,
                pipeline=pipeline,
                state=state,
                restart_provider=True,
                failure_reason="invalid_shape",
            )
            return
        except Exception as exc:
            traceback.print_exc()
            schedule_stage_recovery(
                log_id=log_id,
                is_public=is_public,
                provider_task_id=provider_task_id,
                submitted_at=submitted_at,
                queue_prefix=queue_prefix,
                poll_number=poll_number,
                phase="normalize_render",
                error=exc,
                pipeline=pipeline,
                state=state,
            )
            return

        intermediate_key = f"real_to_render_intermediate/{log_id}.png"
        try:
            with timed_step(
                "s3_upload",
                log_id,
                storage_scope="public" if is_public else "private",
                size_mb=size_mb(len(normalized_png)),
            ):
                object_storage().upload_png(
                    intermediate_key,
                    normalized_png,
                    is_public,
                )
        except Exception as exc:
            traceback.print_exc()
            schedule_stage_recovery(
                log_id=log_id,
                is_public=is_public,
                provider_task_id=provider_task_id,
                submitted_at=submitted_at,
                queue_prefix=queue_prefix,
                poll_number=poll_number,
                phase="s3_upload",
                error=exc,
                pipeline=pipeline,
                state=state,
            )
            return

        save_state(
            log_id,
            provider_status="succeeded",
            progress=100,
            intermediate_key=intermediate_key,
            dimensions=f"{dimensions[0]}x{dimensions[1]}",
            recovery_phase="handoff_pending",
        )

    report_status(
        log_id,
        "pending_skin",
        provider_task_id=provider_task_id,
        provider_submission_state="accepted",
        image_to_skin_edited_result=intermediate_key,
    )
    try:
        with timed_step("enqueue_render_to_uv", log_id):
            enqueue_render_to_uv_once(
                log_id=log_id,
                is_public=is_public,
                intermediate_key=intermediate_key,
                queue_prefix=queue_prefix,
                model_version=model_version,
                dense_uv_checkpoint_file=(
                    pipeline.dense_uv_checkpoint_file
                ),
                DMR_mappings_dir=pipeline.DMR_mappings_dir,
            )
    except Exception as exc:
        traceback.print_exc()
        schedule_stage_recovery(
            log_id=log_id,
            is_public=is_public,
            provider_task_id=provider_task_id,
            submitted_at=submitted_at,
            queue_prefix=queue_prefix,
            poll_number=poll_number,
            phase="enqueue_render_to_uv",
            error=exc,
            pipeline=pipeline,
            state=state,
            backend_status="pending_skin",
            image_to_skin_edited_result=intermediate_key,
        )
        return

    save_state(
        log_id,
        terminal_status="handed_off",
        recovery_phase="complete",
        finished_at=time.time(),
    )
