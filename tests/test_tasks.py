import io
import json
from types import SimpleNamespace

import pytest
import requests
from PIL import Image
from rq.exceptions import NoSuchJobError

import tasks
from images import InvalidShapeError
from provider import ProviderStatus, ProviderTaskFailure


MODEL_VERSION = "SKING_DDJ_v66"
PIPELINE_PAYLOAD = {
    "prompt_file": "real_to_render.zh-hans.txt",
    "template_files": [
        "template41.png",
        "template51.png",
        "template52.png",
    ],
    "provider_model": "nano-banana-pro",
    "image_size": "1K",
    "aspect_ratio": "1:1",
    "dense_uv_checkpoint_file": "SKING_DDJ_v66.pt",
    "DMR_mappings_dir": "mappings_256x512",
}


class FailedProvider:
    def get_status(self, task_id):
        return ProviderStatus(
            task_id=task_id,
            status="failed",
            progress=10,
            result_url=None,
            content=None,
            failure_reason="error",
            error="provider error",
        )


class ViolationProvider:
    def get_status(self, task_id):
        return ProviderStatus(
            task_id=task_id,
            status="violation",
            progress=100,
            result_url=None,
            content=None,
            failure_reason="third_party_policy_code",
            error="Third-party refusal text must not be exposed",
        )


class SucceededProvider:
    def get_status(self, task_id):
        return ProviderStatus(
            task_id=task_id,
            status="succeeded",
            progress=100,
            result_url="https://example.invalid/result.png",
            content=None,
            failure_reason=None,
            error=None,
        )

    def download_result(self, result_url):
        buffer = io.BytesIO()
        Image.new("RGB", (1024, 1024), "white").save(
            buffer,
            format="PNG",
        )
        return buffer.getvalue()


class RunningProvider:
    def get_status(self, task_id):
        return ProviderStatus(
            task_id=task_id,
            status="running",
            progress=80,
            result_url=None,
            content=None,
            failure_reason=None,
            error=None,
        )


class DownloadTimeoutProvider(SucceededProvider):
    def download_result(self, result_url):
        raise requests.ReadTimeout("result CDN stalled")


def poll_settings(**overrides):
    values = {
        "max_wait": 320,
        "hard_wait": 1800,
        "poll_interval": 10,
        "delayed_poll_interval": 60,
        "result_recovery_window": 5400,
        "recovery_retry_intervals": (2, 5, 15, 30, 60),
        "job_timeout": 320,
        "group_job_timeout": 3600,
        "stage2_wait_timeout": 1800,
        "stage2_poll_interval": 0.01,
        "stage2_queue_base": "queue_render_to_uv",
        "group_lease_ttl": 120,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _patch_state_store(monkeypatch, initial=None):
    state = dict(initial or {})
    saved = []

    def load(log_id):
        return state.copy()

    def save(log_id, **fields):
        saved.append((log_id, fields))
        for key, value in fields.items():
            if value is not None:
                state[key] = str(value)

    monkeypatch.setattr(tasks, "load_state", load)
    monkeypatch.setattr(tasks, "save_state", save)
    return state, saved


def test_timed_step_logs_duration_size_and_outcome(monkeypatch):
    messages = []
    clock = iter((10.0, 10.125))
    monkeypatch.setattr(tasks.time, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(
        tasks.logger,
        "info",
        lambda message: messages.append(message),
    )

    with tasks.timed_step("s3_download", "log-timing") as timing:
        timing["size_mb"] = tasks.size_mb(2 * 1024 * 1024)

    payload = json.loads(messages[0])
    assert payload == {
        "event": "real_to_render_step",
        "stage": "real_to_render",
        "step": "s3_download",
        "log_id": "log-timing",
        "duration_seconds": 0.125,
        "size_mb": 2.0,
        "outcome": "succeeded",
    }


def test_timed_step_logs_failed_operation(monkeypatch):
    messages = []
    clock = iter((20.0, 20.25))
    monkeypatch.setattr(tasks.time, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(
        tasks.logger,
        "info",
        lambda message: messages.append(message),
    )

    with pytest.raises(TimeoutError):
        with tasks.timed_step("provider_submit_api", "log-error"):
            raise TimeoutError("request timed out")

    payload = json.loads(messages[0])
    assert payload["duration_seconds"] == 0.25
    assert payload["outcome"] == "failed"
    assert payload["error_type"] == "TimeoutError"


def test_provider_failure_stops_immediately(monkeypatch):
    failures = []
    sleeps = []
    monkeypatch.setattr(tasks, "get_settings", poll_settings)
    _patch_state_store(monkeypatch)
    monkeypatch.setattr(tasks, "provider_client", lambda model: FailedProvider())
    monkeypatch.setattr(
        tasks,
        "fail_stage",
        lambda *args, **kwargs: failures.append((args, kwargs)),
    )
    monkeypatch.setattr(
        tasks,
        "_sleep_cancellable",
        lambda log_id, sec: (sleeps.append(sec) or True),
    )
    monkeypatch.setattr(tasks.time, "time", lambda: 100.0)

    tasks.poll_real_to_render(
        "log-1",
        True,
        "provider-1",
        submitted_at=0.0,
        model_version=MODEL_VERSION,
        pipeline=PIPELINE_PAYLOAD,
    )

    assert len(failures) == 1
    assert failures[0][1]["failure_reason"] == "error"
    assert sleeps == []


def test_provider_violation_stops_without_retrying(monkeypatch):
    failures = []
    sleeps = []
    monkeypatch.setattr(tasks, "get_settings", poll_settings)
    _patch_state_store(monkeypatch)
    monkeypatch.setattr(
        tasks,
        "provider_client",
        lambda model: ViolationProvider(),
    )
    monkeypatch.setattr(
        tasks,
        "fail_stage",
        lambda *args, **kwargs: failures.append((args, kwargs)),
    )
    monkeypatch.setattr(
        tasks,
        "_sleep_cancellable",
        lambda log_id, sec: (sleeps.append(sec) or True),
    )
    monkeypatch.setattr(tasks.time, "time", lambda: 100.0)

    tasks.poll_real_to_render(
        "log-violation",
        True,
        "provider-violation",
        submitted_at=0.0,
        model_version=MODEL_VERSION,
        pipeline=PIPELINE_PAYLOAD,
    )

    assert len(failures) == 1
    assert failures[0][1]["failure_reason"] == "violation"
    assert failures[0][0][1] == (
        "The image contains invalid or prohibited content."
    )
    assert sleeps == []


def test_hard_stage_timeout_fails_only_after_provider_still_reports_running(
    monkeypatch,
):
    failures = []
    monkeypatch.setattr(tasks, "get_settings", poll_settings)
    _patch_state_store(monkeypatch)
    monkeypatch.setattr(
        tasks,
        "provider_client",
        lambda model: RunningProvider(),
    )
    monkeypatch.setattr(
        tasks,
        "fail_stage",
        lambda *args, **kwargs: failures.append((args, kwargs)),
    )
    monkeypatch.setattr(
        tasks,
        "_sleep_cancellable",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("timeout must not keep polling")
        ),
    )
    monkeypatch.setattr(tasks.time, "time", lambda: 1801.0)

    tasks.poll_real_to_render(
        "log-2",
        False,
        "provider-2",
        submitted_at=0.0,
        model_version=MODEL_VERSION,
        pipeline=PIPELINE_PAYLOAD,
    )

    assert len(failures) == 1
    assert failures[0][1]["failure_reason"] == "provider_hard_timeout"


def test_invalid_shape_fails_before_upload_and_handoff(monkeypatch):
    failures = []
    monkeypatch.setattr(tasks, "get_settings", poll_settings)
    _patch_state_store(monkeypatch)
    monkeypatch.setattr(
        tasks,
        "provider_client",
        lambda model: SucceededProvider(),
    )
    monkeypatch.setattr(
        tasks,
        "fail_stage",
        lambda *args, **kwargs: failures.append((args, kwargs)),
    )
    monkeypatch.setattr(
        tasks,
        "validate_combined_render_shape",
        lambda content: (_ for _ in ()).throw(InvalidShapeError()),
    )
    monkeypatch.setattr(
        tasks,
        "object_storage",
        lambda: (_ for _ in ()).throw(
            AssertionError("invalid shape must not be uploaded")
        ),
    )
    monkeypatch.setattr(
        tasks,
        "enqueue_render_to_uv_once",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("invalid shape must not be handed off")
        ),
    )
    monkeypatch.setattr(tasks.time, "time", lambda: 100.0)

    tasks.poll_real_to_render(
        "log-invalid-shape",
        True,
        "provider-invalid-shape",
        submitted_at=0.0,
        model_version=MODEL_VERSION,
        pipeline=PIPELINE_PAYLOAD,
    )

    assert len(failures) == 1
    assert isinstance(failures[0][0][1], InvalidShapeError)
    assert failures[0][1]["failure_reason"] == "invalid_shape"


def test_soft_timeout_keeps_polling_at_slower_interval_until_succeeded(monkeypatch):
    sleeps = []
    failures = []
    reports = []
    handoffs = []
    waited = []
    clock = [321.0]
    calls = [0]

    class EventuallySucceededProvider(SucceededProvider):
        def get_status(self, task_id):
            calls[0] += 1
            if calls[0] == 1:
                return ProviderStatus(
                    task_id=task_id,
                    status="running",
                    progress=80,
                    result_url=None,
                    content=None,
                    failure_reason="",
                    error="",
                )
            return super().get_status(task_id)

    monkeypatch.setattr(tasks, "get_settings", poll_settings)
    _patch_state_store(monkeypatch)
    monkeypatch.setattr(
        tasks,
        "provider_client",
        lambda model: EventuallySucceededProvider(),
    )
    monkeypatch.setattr(
        tasks,
        "report_status",
        lambda *args, **kwargs: reports.append((args, kwargs)),
    )
    monkeypatch.setattr(
        tasks,
        "fail_stage",
        lambda *args, **kwargs: failures.append((args, kwargs)),
    )
    monkeypatch.setattr(
        tasks,
        "validate_combined_render_shape",
        lambda content: 1.0,
    )
    monkeypatch.setattr(
        tasks,
        "object_storage",
        lambda: SimpleNamespace(upload_png=lambda *args: "key"),
    )
    monkeypatch.setattr(
        tasks,
        "enqueue_render_to_uv_once",
        lambda **kwargs: handoffs.append(kwargs),
    )
    monkeypatch.setattr(
        tasks,
        "wait_for_render_to_uv",
        lambda log_id: (waited.append(log_id) or "done:success"),
    )
    monkeypatch.setattr(tasks.time, "time", lambda: clock[0])

    def fake_sleep(log_id, seconds):
        sleeps.append(seconds)
        clock[0] += seconds
        return True

    monkeypatch.setattr(tasks, "_sleep_cancellable", fake_sleep)

    tasks.poll_real_to_render(
        "log-delayed",
        True,
        "provider-delayed",
        submitted_at=0.0,
        model_version=MODEL_VERSION,
        pipeline=PIPELINE_PAYLOAD,
    )

    assert failures == []
    assert sleeps == [60]
    assert any(kwargs.get("provider_delayed") is True for _, kwargs in reports)
    assert len(handoffs) == 1
    assert waited == ["log-delayed"]


def test_result_download_timeout_is_retried_in_group_and_can_succeed(monkeypatch):
    sleeps = []
    failures = []
    reports = []
    attempts = [0]

    class FlakyDownloadProvider(SucceededProvider):
        def download_result(self, result_url):
            attempts[0] += 1
            if attempts[0] == 1:
                raise requests.ReadTimeout("result CDN stalled")
            return super().download_result(result_url)

    monkeypatch.setattr(tasks, "get_settings", poll_settings)
    _patch_state_store(monkeypatch)
    monkeypatch.setattr(
        tasks,
        "provider_client",
        lambda model: FlakyDownloadProvider(),
    )
    monkeypatch.setattr(
        tasks,
        "report_status",
        lambda *args, **kwargs: reports.append((args, kwargs)),
    )
    monkeypatch.setattr(
        tasks,
        "fail_stage",
        lambda *args, **kwargs: failures.append((args, kwargs)),
    )
    monkeypatch.setattr(tasks, "validate_combined_render_shape", lambda _: 1.0)
    monkeypatch.setattr(
        tasks,
        "object_storage",
        lambda: SimpleNamespace(upload_png=lambda *args: "key"),
    )
    monkeypatch.setattr(tasks, "enqueue_render_to_uv_once", lambda **kwargs: object())
    monkeypatch.setattr(tasks, "wait_for_render_to_uv", lambda log_id: "done:success")
    monkeypatch.setattr(
        tasks,
        "_sleep_cancellable",
        lambda log_id, sec: (sleeps.append(sec) or True),
    )
    monkeypatch.setattr(tasks.time, "time", lambda: 100.0)

    tasks.poll_real_to_render(
        "log-download-retry",
        True,
        "provider-download-retry",
        submitted_at=0.0,
        model_version=MODEL_VERSION,
        pipeline=PIPELINE_PAYLOAD,
    )

    assert failures == []
    assert attempts[0] == 2
    assert sleeps == [2]
    assert any(
        kwargs.get("error_origin") == "provider_result_download"
        and kwargs.get("retrying") is True
        for _, kwargs in reports
    )


def test_result_download_forbidden_fails_without_retry(monkeypatch):
    sleeps = []
    failures = []
    state, saved = _patch_state_store(
        monkeypatch,
        {
            "provider_status": "refresh_result_url",
            "result_url": "",
            "result_deadline": "200.0",
            "result_url_obtained_at": "50.0",
        },
    )

    class ExpiredResultProvider(SucceededProvider):
        def download_result(self, result_url):
            response = requests.Response()
            response.status_code = 403
            raise requests.HTTPError("expired result URL", response=response)

    monkeypatch.setattr(tasks, "get_settings", poll_settings)
    monkeypatch.setattr(
        tasks,
        "provider_client",
        lambda model: ExpiredResultProvider(),
    )
    monkeypatch.setattr(tasks, "report_status", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        tasks,
        "_sleep_cancellable",
        lambda log_id, sec: (sleeps.append(sec) or True),
    )
    monkeypatch.setattr(
        tasks,
        "fail_stage",
        lambda *args, **kwargs: failures.append((args, kwargs)),
    )
    monkeypatch.setattr(tasks.time, "time", lambda: 100.0)

    tasks.poll_real_to_render(
        "log-result-refresh",
        True,
        "provider-result-refresh",
        submitted_at=0.0,
        model_version=MODEL_VERSION,
        pipeline=PIPELINE_PAYLOAD,
    )

    succeeded_update = next(
        fields
        for _, fields in saved
        if fields.get("provider_status") == "succeeded"
        and "result_deadline" in fields
    )
    assert succeeded_update["result_deadline"] == 200.0
    assert succeeded_update["result_url_obtained_at"] == "50.0"
    assert len(failures) == 1
    assert sleeps == []


def test_handoff_failure_keeps_pending_skin_and_retries_in_group(monkeypatch):
    sleeps = []
    reports = []
    attempts = [0]
    waited = []
    _patch_state_store(
        monkeypatch,
        {
            "intermediate_key": "real_to_render_intermediate/log-handoff.png",
            "recovery_phase": "handoff_pending",
        },
    )
    monkeypatch.setattr(tasks, "get_settings", poll_settings)
    monkeypatch.setattr(
        tasks,
        "report_status",
        lambda *args, **kwargs: reports.append((args, kwargs)),
    )

    def flaky_handoff(**kwargs):
        attempts[0] += 1
        if attempts[0] == 1:
            raise ConnectionError("Redis unavailable")
        return object()

    monkeypatch.setattr(tasks, "enqueue_render_to_uv_once", flaky_handoff)
    monkeypatch.setattr(
        tasks,
        "wait_for_render_to_uv",
        lambda log_id: (waited.append(log_id) or "done:success"),
    )
    monkeypatch.setattr(
        tasks,
        "_sleep_cancellable",
        lambda log_id, sec: (sleeps.append(sec) or True),
    )

    tasks.poll_real_to_render(
        "log-handoff",
        False,
        "provider-handoff",
        submitted_at=0.0,
        model_version=MODEL_VERSION,
        pipeline=PIPELINE_PAYLOAD,
    )

    assert attempts[0] == 2
    assert reports[0][0][1] == "pending_skin"
    assert reports[0][1]["image_to_skin_edited_result"] == (
        "real_to_render_intermediate/log-handoff.png"
    )
    assert "edited_result" not in reports[0][1]
    assert reports[-1][0][1] == "pending_skin"
    assert reports[-1][1]["image_to_skin_edited_result"] == (
        "real_to_render_intermediate/log-handoff.png"
    )
    assert "edited_result" not in reports[-1][1]
    assert reports[-1][1]["error_origin"] == "enqueue_render_to_uv"
    assert sleeps == [2]
    assert waited == ["log-handoff"]


@pytest.mark.parametrize("promoted", [False, True])
def test_poll_job_uses_configured_hard_timeout(monkeypatch, promoted):
    captured = {}

    class FakeQueue:
        def __init__(self, name, connection=None):
            captured["name"] = name

        def enqueue_in(self, delay, task, **kwargs):
            captured["delay"] = delay
            captured["task"] = task
            captured.update(kwargs)
            return object()

    monkeypatch.setattr(
        tasks,
        "get_settings",
        lambda: SimpleNamespace(
            poll_interval=10,
            job_timeout=320,
            group_job_timeout=3600,
        ),
    )
    monkeypatch.setattr(tasks, "Queue", FakeQueue)
    monkeypatch.setattr(
        tasks,
        "redis_connection",
        lambda: SimpleNamespace(get=lambda key: b"1" if promoted else None),
    )
    monkeypatch.setattr(
        tasks.Job,
        "fetch",
        lambda *args, **kwargs: (_ for _ in ()).throw(NoSuchJobError),
    )

    tasks.schedule_poll(
        log_id="log-timeout",
        is_public=True,
        provider_task_id="provider-timeout",
        submitted_at=0.0,
        queue_prefix="",
        poll_number=1,
        model_version=MODEL_VERSION,
        pipeline=tasks.SkinPipelineParams.from_payload(PIPELINE_PAYLOAD),
    )

    assert captured["name"] == ("high_" if promoted else "") + "queue_real_to_render"
    assert captured["args"][4] == ("high_" if promoted else "")
    assert captured["task"] == "tasks.poll_real_to_render"
    assert captured["args"][-2] == MODEL_VERSION
    assert captured["args"][-1] == PIPELINE_PAYLOAD
    assert captured["job_timeout"] == 3600
    assert captured["retry"].max == 5


@pytest.mark.parametrize("promoted", [False, True])
def test_render_to_uv_handoff_has_bounded_rq_retry(monkeypatch, promoted):
    captured = {}
    deleted_keys = []

    class FakeQueue:
        def __init__(self, name, connection=None):
            captured["name"] = name

        def enqueue(self, task, **kwargs):
            captured["task"] = task
            captured.update(kwargs)
            return object()

    monkeypatch.setattr(
        tasks,
        "get_settings",
        lambda: SimpleNamespace(
            render_to_uv_task="worker_tasks.task_render_to_uv",
            render_to_uv_job_timeout=120,
            render_to_uv_retry_max=5,
            render_to_uv_retry_intervals=(5, 15, 30, 60, 120),
            stage2_queue_base="queue_render_to_uv",
        ),
    )
    monkeypatch.setattr(tasks, "Queue", FakeQueue)
    monkeypatch.setattr(
        tasks,
        "redis_connection",
        lambda: SimpleNamespace(
            get=lambda key: b"1" if promoted else None,
            delete=lambda key: deleted_keys.append(key),
        ),
    )
    monkeypatch.setattr(
        tasks.Job,
        "fetch",
        lambda *args, **kwargs: (_ for _ in ()).throw(NoSuchJobError),
    )

    tasks.enqueue_render_to_uv_once(
        log_id="log-gpu-retry",
        is_public=True,
        intermediate_key="real_to_render_intermediate/log-gpu-retry.png",
        queue_prefix="",
        model_version=MODEL_VERSION,
        dense_uv_checkpoint_file="SKING_DDJ_v66.pt",
        DMR_mappings_dir="mappings_256x512",
    )

    assert captured["name"] == ("high_" if promoted else "") + "queue_render_to_uv"
    assert captured["args"][-3:] == (
        MODEL_VERSION,
        "SKING_DDJ_v66.pt",
        "mappings_256x512",
    )
    assert captured["retry"].max == 5
    assert captured["retry"].intervals == [5, 15, 30, 60, 120]
    assert deleted_keys == ["generation:render_to_uv:done:log-gpu-retry"]


def test_interrupted_submit_resumes_existing_provider_task_without_resubmit(monkeypatch):
    handoffs = []
    waited = []
    polled = []

    class ResumeOnlyProvider(SucceededProvider):
        def submit(self, **kwargs):
            raise AssertionError("resumed submit must not call provider submit")

        def get_status(self, task_id):
            polled.append(task_id)
            return super().get_status(task_id)

    monkeypatch.setattr(tasks, "get_settings", poll_settings)
    state, _ = _patch_state_store(
        monkeypatch,
        {
            "provider_task_id": "provider-existing",
            "submitted_at": "100.0",
            "poll_number": "3",
        },
    )
    monkeypatch.setattr(tasks, "report_status", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        tasks,
        "object_storage",
        lambda: SimpleNamespace(
            download=lambda *args: (_ for _ in ()).throw(
                AssertionError("resumed submit must not download source from S3")
            ),
            upload_png=lambda *args: "key",
        ),
    )
    monkeypatch.setattr(
        tasks,
        "provider_client",
        lambda model: ResumeOnlyProvider(),
    )
    monkeypatch.setattr(tasks, "validate_combined_render_shape", lambda _: 1.0)
    monkeypatch.setattr(
        tasks,
        "enqueue_render_to_uv_once",
        lambda **kwargs: handoffs.append(kwargs),
    )
    monkeypatch.setattr(
        tasks,
        "wait_for_render_to_uv",
        lambda log_id: (waited.append(log_id) or "done:success"),
    )

    tasks.submit_real_to_render(
        "log-resume",
        True,
        "uploads/log-resume.png",
        "image/png",
        "high_",
        MODEL_VERSION,
        PIPELINE_PAYLOAD,
    )

    assert polled == ["provider-existing"]
    assert len(handoffs) == 1
    assert waited == ["log-resume"]
    assert state["terminal_status"] == "completed"


def test_submit_read_timeout_retries_in_group_and_can_succeed(monkeypatch):
    sleeps = []
    reports = []
    failures = []
    attempts = [0]
    waited = []

    class FakeStorage:
        def download(self, source, is_public):
            return b"source-image"

        def upload_png(self, *args):
            return args[0]

    class FlakySubmitProvider(SucceededProvider):
        def submit(self, **kwargs):
            attempts[0] += 1
            if attempts[0] == 1:
                raise requests.ReadTimeout("acceptance is uncertain")
            return "provider-2"

    monkeypatch.setattr(tasks, "get_settings", poll_settings)
    state, saved = _patch_state_store(monkeypatch)
    monkeypatch.setattr(tasks, "object_storage", lambda: FakeStorage())
    monkeypatch.setattr(tasks, "image_data_url", lambda *args: "source")
    monkeypatch.setattr(tasks, "template_data_urls", lambda paths: [])
    monkeypatch.setattr(
        tasks,
        "load_stage1_assets",
        lambda pipeline: ("prompt", ()),
    )
    monkeypatch.setattr(
        tasks,
        "provider_client",
        lambda model: FlakySubmitProvider(),
    )
    monkeypatch.setattr(tasks, "validate_combined_render_shape", lambda _: 1.0)
    monkeypatch.setattr(tasks, "enqueue_render_to_uv_once", lambda **kwargs: object())
    monkeypatch.setattr(
        tasks,
        "wait_for_render_to_uv",
        lambda log_id: (waited.append(log_id) or "done:success"),
    )
    monkeypatch.setattr(
        tasks,
        "_sleep_cancellable",
        lambda log_id, sec: (sleeps.append(sec) or True),
    )
    monkeypatch.setattr(
        tasks,
        "report_status",
        lambda *args, **kwargs: reports.append((args, kwargs)),
    )
    monkeypatch.setattr(
        tasks,
        "fail_stage",
        lambda *args, **kwargs: failures.append((args, kwargs)),
    )

    tasks.submit_real_to_render(
        "log-submit-timeout",
        True,
        "uploads/log-submit-timeout.png",
        model_version=MODEL_VERSION,
        pipeline=PIPELINE_PAYLOAD,
    )

    assert failures == []
    assert attempts[0] == 2
    assert any(
        fields.get("submission_state") == "in_flight"
        for _, fields in saved
    )
    assert any(
        fields.get("submission_state") == "retry_pending"
        and fields.get("retry_count") == 1
        for _, fields in saved
    )
    assert sleeps == [2, 10]
    assert state["terminal_status"] == "completed"
    assert waited == ["log-submit-timeout"]


@pytest.mark.parametrize("submission_state", ["in_flight", "unknown"])
def test_uncertain_submit_is_never_resubmitted(
    monkeypatch,
    submission_state,
):
    reports = []
    monkeypatch.setattr(tasks, "get_settings", poll_settings)
    _patch_state_store(monkeypatch, {"submission_state": submission_state})
    monkeypatch.setattr(
        tasks,
        "report_status",
        lambda *args, **kwargs: reports.append((args, kwargs)),
    )
    monkeypatch.setattr(
        tasks,
        "provider_client",
        lambda model: (_ for _ in ()).throw(
            AssertionError("uncertain submission must not be repeated")
        ),
    )

    tasks.submit_real_to_render(
        "log-unknown",
        True,
        "uploads/log-unknown.png",
        model_version=MODEL_VERSION,
        pipeline=PIPELINE_PAYLOAD,
    )

    assert reports[-1][1]["provider_submission_state"] == "unknown"
    assert reports[-1][1]["requires_reconciliation"] is True


def test_submit_rejects_model_change_before_provider_call(monkeypatch):
    reports = []
    monkeypatch.setattr(tasks, "get_settings", poll_settings)
    _patch_state_store(monkeypatch, {"model_version": "SKING_DDJ_v67"})
    monkeypatch.setattr(
        tasks,
        "report_status",
        lambda *args, **kwargs: reports.append((args, kwargs)),
    )
    monkeypatch.setattr(
        tasks,
        "object_storage",
        lambda: (_ for _ in ()).throw(
            AssertionError("mismatched pipeline must not access the source")
        ),
    )

    tasks.submit_real_to_render(
        "log-pipeline-mismatch",
        True,
        "uploads/log-pipeline-mismatch.png",
        model_version=MODEL_VERSION,
        pipeline=PIPELINE_PAYLOAD,
    )

    assert reports == [
        (
            ("log-pipeline-mismatch", "failed"),
            {
                "model_version": MODEL_VERSION,
                "error_origin": "model_pipeline_error",
                "error_msg": "The request failed for an unknown reason.",
            },
        )
    ]


@pytest.fixture
def retry_flow(monkeypatch):
    """Run real task-group transitions with persisted state and no external I/O."""
    state = {}
    reports = []
    sleeps = []
    waits = []
    flow = SimpleNamespace(
        state=state,
        reports=reports,
        sleeps=sleeps,
        waits=waits,
        submissions=0,
        queries=0,
        downloads=0,
        uploads=0,
        handoffs=0,
        submit_error=None,
        status_error=None,
        download_error=None,
        shape_error=None,
        handoff_error=None,
        status="succeeded",
        error="",
        stage2_outcome="done:success",
        on_submit=None,
        on_status=None,
        on_validate=None,
        on_handoff=None,
        cancelled=False,
    )

    def save(log_id, **fields):
        state.update(
            {key: str(value) for key, value in fields.items() if value is not None}
        )

    class Provider(SucceededProvider):
        def submit(self, **kwargs):
            flow.submissions += 1
            if flow.on_submit:
                flow.on_submit(flow, kwargs)
            if flow.submit_error:
                raise flow.submit_error
            return f"provider-{flow.submissions}"

        def get_status(self, task_id):
            flow.queries += 1
            if flow.on_status:
                flow.on_status(flow, task_id)
            if flow.status_error:
                raise flow.status_error
            return ProviderStatus.from_payload({
                "id": task_id,
                "status": flow.status,
                "error": flow.error,
                "results": [{"url": f"https://example.invalid/{task_id}.png"}],
            })

        def download_result(self, url):
            flow.downloads += 1
            if flow.download_error:
                raise flow.download_error
            return b"render"

    def validate(content):
        if flow.on_validate:
            flow.on_validate(flow)
        if flow.shape_error:
            raise flow.shape_error
        return 1.0

    def upload(*args):
        flow.uploads += 1

    def handoff(**kwargs):
        if flow.on_handoff:
            flow.on_handoff(flow, kwargs)
        if flow.handoff_error:
            raise flow.handoff_error
        flow.handoffs += 1
        return SimpleNamespace(id="generation_retry-flow_render_to_uv")

    def fake_wait(log_id):
        waits.append(log_id)
        return flow.stage2_outcome

    def fake_sleep(log_id, seconds):
        sleeps.append(seconds)
        return not flow.cancelled

    flow.start = lambda: tasks.submit_real_to_render(
        "retry-flow",
        True,
        "uploads/source.png",
        "image/png",
        "high_",
        MODEL_VERSION,
        PIPELINE_PAYLOAD,
    )
    monkeypatch.setattr(tasks, "get_settings", poll_settings)
    monkeypatch.setattr(tasks, "load_state", lambda log_id: state.copy())
    monkeypatch.setattr(tasks, "save_state", save)
    monkeypatch.setattr(
        tasks,
        "report_status",
        lambda log_id, status, **fields: reports.append({"status": status, **fields}),
    )
    monkeypatch.setattr(tasks, "provider_client", lambda model: Provider())
    monkeypatch.setattr(
        tasks,
        "object_storage",
        lambda: SimpleNamespace(download=lambda *args: b"source", upload_png=upload),
    )
    monkeypatch.setattr(tasks, "image_data_url", lambda *args: "data:source")
    monkeypatch.setattr(tasks, "template_data_urls", lambda paths: [])
    monkeypatch.setattr(tasks, "load_stage1_assets", lambda pipeline: ("prompt", ()))
    monkeypatch.setattr(
        tasks,
        "normalize_combined_render",
        lambda content: (b"normalized", (1024, 1024)),
    )
    monkeypatch.setattr(tasks, "validate_combined_render_shape", validate)
    monkeypatch.setattr(tasks, "enqueue_render_to_uv_once", handoff)
    monkeypatch.setattr(tasks, "wait_for_render_to_uv", fake_wait)
    monkeypatch.setattr(tasks, "_sleep_cancellable", fake_sleep)
    monkeypatch.setattr(tasks, "is_task_cancelled", lambda log_id: flow.cancelled)
    return flow


@pytest.mark.parametrize("failure", ["generate_failed", "invalid_shape"])
def test_generation_retries_three_times_then_fails(retry_flow, failure):
    flow = retry_flow
    if failure == "generate_failed":
        flow.status, flow.error = "failed", "generate failed"
    else:
        flow.shape_error = InvalidShapeError(0.90)
    flow.start()
    assert flow.submissions == 4
    assert flow.state["retry_count"] == "3"
    assert flow.state["terminal_status"] == "failed"
    assert flow.reports[-1]["failure_reason"] == failure
    assert flow.uploads == flow.handoffs == 0
    assert flow.waits == []
    assert len([report for report in flow.reports if report["status"] == "failed"]) == 1


@pytest.mark.parametrize("phase", ["submit", "status", "download"])
def test_network_retries_are_bounded_across_persisted_state(retry_flow, phase):
    flow = retry_flow
    setattr(flow, f"{phase}_error", requests.ReadTimeout("network unavailable"))
    flow.start()
    assert flow.state["retry_count"] == "3"
    assert flow.reports[-1]["status"] == "failed"
    assert "network error" in flow.reports[-1]["error_msg"]
    assert flow.submissions == (4 if phase == "submit" else 1)
    assert flow.queries == (4 if phase == "status" else 1 if phase == "download" else 0)
    assert flow.downloads == (4 if phase == "download" else 0)
    assert flow.uploads == flow.handoffs == 0
    assert flow.waits == []


def test_mixed_failures_share_retry_budget_and_complete_task_group(retry_flow):
    flow = retry_flow
    flow.submit_error = requests.ConnectionError("connection refused")

    def on_submit(f, kwargs):
        if f.submissions == 1:
            return
        f.submit_error = None
        if f.submissions == 2:
            f.status, f.error = "failed", "generate failed"
        elif f.submissions == 3:
            f.status, f.error = "succeeded", ""
            f.shape_error = InvalidShapeError()
        else:
            f.status, f.error = "succeeded", ""
            f.shape_error = None

    flow.on_submit = on_submit
    flow.start()
    assert flow.state["retry_count"] == "3"
    assert flow.state["terminal_status"] == "completed"
    assert flow.state["stage2_outcome"] == "done:success"
    assert flow.submissions == 4
    assert flow.uploads == flow.handoffs == 1
    assert flow.waits == ["retry-flow"]
    assert all(report["status"] != "failed" for report in flow.reports)


@pytest.mark.parametrize("status,error", [
    ("violation", "我没法处理这个文件。"),
    ("failed", "Invalid input parameters"),
    ("unexpected", "Unknown status"),
])
def test_non_retryable_results_fail_immediately_in_english(retry_flow, status, error):
    flow = retry_flow
    flow.status, flow.error = status, error
    flow.start()
    assert flow.submissions == 1
    assert flow.reports[-1]["status"] == "failed"
    expected = tasks.VIOLATION_ERROR_MESSAGE if status == "violation" else tasks.UNKNOWN_ERROR_MESSAGE
    assert flow.reports[-1]["error_msg"] == expected
    assert flow.handoffs == 0
    assert flow.waits == []


@pytest.mark.parametrize("phase", ["submit", "status", "download"])
@pytest.mark.parametrize("status_code", [400, 401, 403, 408, 429, 500, 503])
def test_http_errors_retry_only_transient_status_codes(retry_flow, phase, status_code):
    flow = retry_flow
    response = requests.Response()
    response.status_code = status_code
    setattr(flow, f"{phase}_error", requests.HTTPError("HTTP failure", response=response))
    flow.start()
    if status_code in {408, 429, 500, 503}:
        assert flow.state["retry_count"] == "3"
        assert flow.reports[-1]["status"] == "failed"
    else:
        assert flow.state.get("retry_count") is None
        assert flow.reports[-1]["status"] == "failed"


def test_late_poll_from_previous_generation_is_ignored(retry_flow):
    flow = retry_flow
    flow.state.update({
        "provider_task_id": "provider-2",
        "poll_number": "3",
        "retry_count": "1",
        "model_version": MODEL_VERSION,
        "pipeline_json": json.dumps(PIPELINE_PAYLOAD, sort_keys=True),
    })
    tasks.poll_real_to_render(
        log_id="retry-flow",
        is_public=True,
        provider_task_id="provider-1",
        submitted_at=0.0,
        queue_prefix="high_",
        poll_number=4,
        model_version=MODEL_VERSION,
        pipeline=PIPELINE_PAYLOAD,
    )
    assert flow.queries == 0
    assert flow.submissions == 0
    assert flow.handoffs == 0


def test_handoff_network_failure_exhausts_budget_without_regeneration(retry_flow):
    flow = retry_flow
    flow.handoff_error = ConnectionError("Redis unavailable")
    flow.start()
    assert flow.submissions == flow.uploads == 1
    assert flow.state["retry_count"] == "3"
    assert flow.reports[-1]["status"] == "failed"
    assert flow.reports[-1]["failure_reason"] == "enqueue_render_to_uv"
    assert flow.reports[-1]["stage"] == "render_to_uv"
    assert flow.waits == []


def test_recovery_after_handoff_waits_for_stage2_without_re_enqueuing(retry_flow):
    flow = retry_flow
    flow.state.update({
        "provider_task_id": "provider-1",
        "intermediate_key": "real_to_render_intermediate/retry-flow.png",
        "recovery_phase": "waiting_render_to_uv",
        "model_version": MODEL_VERSION,
        "pipeline_json": json.dumps(PIPELINE_PAYLOAD, sort_keys=True),
    })
    flow.start()
    assert flow.submissions == 0
    assert flow.queries == 0
    assert flow.uploads == 0
    assert flow.handoffs == 0
    assert flow.waits == ["retry-flow"]
    assert flow.state["terminal_status"] == "completed"


def test_cancellation_during_stage1_skips_stage2(retry_flow):
    flow = retry_flow

    def cancel_during_status(f, task_id):
        f.cancelled = True
        f.status = "running"

    flow.on_status = cancel_during_status
    flow.start()
    assert flow.submissions == 1
    assert flow.handoffs == 0
    assert flow.waits == []
    assert flow.state["terminal_status"] == "cancelled"
    assert all(report["status"] != "failed" for report in flow.reports)


def test_job_failure_callback_does_not_fail_after_stage2_handoff(monkeypatch):
    failures = []
    monkeypatch.setattr(
        tasks,
        "redis_connection",
        lambda: SimpleNamespace(hget=lambda *args: b"provider-1"),
    )
    monkeypatch.setattr(
        tasks,
        "load_state",
        lambda log_id: {
            "provider_task_id": "provider-1",
            "intermediate_key": "real_to_render_intermediate/log-handed.png",
            "recovery_phase": "waiting_render_to_uv",
        },
    )
    monkeypatch.setattr(
        tasks,
        "fail_stage",
        lambda *args, **kwargs: failures.append((args, kwargs)),
    )
    job = SimpleNamespace(
        args=("log-handed", True, "uploads/log-handed.png", "image/png", "", MODEL_VERSION, PIPELINE_PAYLOAD),
        func_name="tasks.submit_real_to_render",
        retries_left=0,
    )
    tasks.real_to_render_job_failure(job, None, RuntimeError, RuntimeError("timeout"), None)
    assert failures == []


def test_contended_stage_lock_keeps_recovered_job_queued(monkeypatch):
    from contextlib import nullcontext
    monkeypatch.setattr(tasks, "stage_task_lock", lambda log_id: nullcontext(False))
    monkeypatch.setattr(tasks, "get_settings", poll_settings)
    monkeypatch.setattr(tasks, "load_state", lambda log_id: pytest.fail("locked task must not execute"))
    result = tasks.submit_real_to_render("locked", True, "source.png")
    assert isinstance(result, tasks.Retry)
    assert result.max * result.intervals[0] > 380
    if hasattr(result, "enqueue_at_front"):
        assert result.enqueue_at_front is True


@pytest.mark.parametrize("status,error,retries", [
    ("failed", "generate failed", 3),
    ("violation", "我没法处理这个文件。", 0),
    ("failed", "Something unexpected", 0),
])
def test_immediate_submit_failure_obeys_same_retry_policy(retry_flow, status, error, retries):
    flow = retry_flow
    flow.submit_error = ProviderTaskFailure(ProviderStatus.from_payload({
        "id": "immediate-failure", "status": status, "error": error,
    }))
    flow.start()
    assert flow.submissions == 1 + retries
    assert flow.queries == 0
    assert flow.reports[-1]["status"] == "failed"
    assert len([report for report in flow.reports if report["status"] == "failed"]) == 1


@pytest.mark.parametrize("status,fields,expected_reason", [
    ("processing", {"retrying": True, "error_msg": ""}, None),
    ("failed", {"error_msg": "Image generation failed (generate failed)."}, "Image generation failed (generate failed)."),
    ("failed", {"error_msg": "The generated image did not pass the background validation."}, "The generated image did not pass the background validation."),
    ("failed", {"error_msg": "A network error prevented the request from completing."}, "A network error prevented the request from completing."),
    ("failed", {"error_msg": tasks.VIOLATION_ERROR_MESSAGE}, tasks.VIOLATION_ERROR_MESSAGE),
    ("failed", {}, tasks.UNKNOWN_ERROR_MESSAGE),
    ("processing", {"provider_submission_state": "unknown"}, tasks.UNKNOWN_ERROR_MESSAGE),
])
def test_result_queue_includes_refund_guidance_only_for_terminal_failure(monkeypatch, status, fields, expected_reason):
    queued = []
    connection = SimpleNamespace(
        hget=lambda *args: MODEL_VERSION.encode(),
        lpush=lambda key, payload: queued.append(json.loads(payload)),
    )
    monkeypatch.setattr(tasks, "redis_connection", lambda: connection)
    monkeypatch.setattr(tasks, "get_settings", lambda: SimpleNamespace(result_queue_key="test-results"))
    tasks.report_status("test-refund-message", status, **fields)
    payload = queued[0]
    if expected_reason is None:
        assert payload["status"] == "processing"
        assert tasks.REFUNDED_CREDITS_MESSAGE not in payload["error_msg"]
    else:
        assert payload["status"] == "failed"
        assert payload["error_msg"] == f"{expected_reason} {tasks.REFUNDED_CREDITS_MESSAGE}"
        tasks.report_status("test-refund-message", "failed", error_msg=payload["error_msg"])
        assert queued[-1]["error_msg"].count(tasks.REFUNDED_CREDITS_MESSAGE) == 1
