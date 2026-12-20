"""Exercise real worker contracts against a temporary, socket-only Redis."""
import hashlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

import inline_uv
import task_group
import tasks
from test_task_group_integration import redis_conn, redis_server  # noqa: F401
from test_tasks import PIPELINE_PAYLOAD, SucceededProvider, poll_settings


_REAL_STAGE_TASK_LOCK = tasks.stage_task_lock
MODEL = "SKING_DDJ_v131"
PIPELINE = {
    **PIPELINE_PAYLOAD,
    "dense_uv_checkpoint_file": MODEL + "/parser.pt",
    "DMR_mappings_dir": MODEL + "/mappings",
    "seed": 0,
}
KEY = "real_to_render_intermediate/example.png"
QUEUE = "results-private-test"


@pytest.fixture
def claim_type(monkeypatch):
    default = Path(__file__).resolve().parents[2] / "entropydrop_gpu_worker"
    root = Path(os.environ.get("RENDER_TO_UV_CLIENT_DIR", default)).resolve()
    if not (root / "uv_claim.py").is_file():
        pytest.skip("Set RENDER_TO_UV_CLIENT_DIR to a compatible GPU worker checkout")
    monkeypatch.syspath_prepend(str(root))
    from uv_claim import UVClaim

    return UVClaim


@pytest.fixture
def pipeline(monkeypatch, redis_conn, tmp_path, claim_type):
    # The unit-test autouse fixture bypasses locking. Exercise the real
    # ownership token on this private Redis instead.
    monkeypatch.setattr(tasks, "stage_task_lock", _REAL_STAGE_TASK_LOCK)
    settings = poll_settings(
        poll_interval=0, state_ttl=3600, result_queue_key=QUEUE, inline_uv=True,
        image_slot=0, local_intermediate_cache_dir=str(tmp_path),
        local_intermediate_cache_ttl=3600, render_to_uv_retry_intervals=(1, 1),
        render_to_uv_retry_max=2,
    )
    run = SimpleNamespace(
        db=redis_conn, source_reads=0, submitted=[], calls=0, writes=[],
        fault="", restored=False, uv_uploads=0, claim=claim_type,
    )
    buf = io.BytesIO()
    Image.new("RGB", (512, 512), (49, 60, 100)).save(buf, format="PNG")
    run.png = buf.getvalue()

    def download(name, public):
        assert public is False
        if name == KEY:
            run.restored = True
            return run.png
        run.source_reads += 1
        return b"source"

    def cancel():
        redis_conn.set(task_group.generation_cancellation_key("example"), "1")

    def upload(name, data, public):
        assert public is False
        if name == KEY:
            assert data == run.png
        else:
            assert name == "generations/example.png" and data == b"skin"
            run.uv_uploads += 1
            if run.fault == "upload" and run.uv_uploads == 1:
                raise IOError("Temporary storage failure")
            if run.fault == "cancel-upload":
                cancel()
        run.writes.append(name)
        return name

    def infer(data):
        assert data == run.png
        run.calls += 1
        if run.fault == "cancel":
            cancel()
        if run.fault == "dead":
            redis_conn.set(task_group.stage_task_lock_key("example"), "other")
        if run.fault == "bad" or (run.fault == "once" and run.calls == 1):
            raise RuntimeError("Retry")
        return b"skin"

    def messages():
        return [json.loads(z) for z in reversed(redis_conn.lrange(QUEUE, 0, -1))]

    class Provider(SucceededProvider):
        def submit(self, **fields):
            assert fields["seed"] == 0
            run.submitted.append(fields["idempotency_key"])
            return "known-provider-id"

    client = inline_uv.LocalUV(
        settings, lambda m: SimpleNamespace(infer_png=infer, close=lambda: None),
        claim_type, MODEL, 0,
    )
    monkeypatch.setattr(tasks, "get_settings", lambda: settings)
    monkeypatch.setattr(tasks, "provider_client", lambda model: Provider())
    monkeypatch.setattr(tasks, "object_storage", lambda: SimpleNamespace(
        download=download, upload_png=upload,
    ))
    monkeypatch.setattr(tasks, "image_data_url", lambda *args: "uri")
    monkeypatch.setattr(tasks, "template_data_urls", lambda paths: [])
    monkeypatch.setattr(tasks, "load_stage1_assets", lambda pipeline: ("prompt", ()))
    monkeypatch.setattr(tasks, "normalize_combined_render", lambda data: (run.png, (512, 512)))
    monkeypatch.setattr(tasks, "validate_combined_render_shape", lambda data: 1.0)
    monkeypatch.setattr(tasks, "_sleep_cancellable", lambda *args: True)
    monkeypatch.setattr(inline_uv.LocalUV, "from_environment", lambda settings: client)
    run.go = lambda: tasks.submit_real_to_render(
        "example", False, "original.png", "image/png", "", MODEL, PIPELINE,
    )
    run.messages = messages
    return run


@pytest.mark.parametrize("fault,expect,calls,writes", [
    ("", "success", 1, 2),
    ("once", "success", 2, 2),
    ("bad", "failed", 3, 1),
    ("upload", "success", 1, 2),
    ("cancel", "cancelled", 1, 1),
    ("cancel-upload", "cancelled", 1, 2),
])
def test_one_receipt_per_task(pipeline, fault, expect, calls, writes):
    run = pipeline
    run.fault = fault
    run.go()
    assert task_group.get_render_to_uv_done(run.db, "example") == expect
    assert len(run.writes) == writes and run.calls == calls
    assert run.db.llen("rq:queue:queue_render_to_uv") == 0
    assert tasks.load_state("example")["stage2_outcome"] == "done:" + expect
    assert run.db.get("generation:uv_owner:example") is None
    run.go()
    assert run.source_reads == len(run.submitted) == 1 and run.calls == calls
    assert not run.restored
    status = [message["status"] for message in run.messages()]
    assert status.count("pending_skin") == status.count("processing_skin") == 1
    assert status.count("success") == (expect == "success")
    assert status.count("failed") == (expect == "failed")
    if expect == "success":
        assert run.messages()[-1]["result"] == "generations/example.png"
        assert run.messages()[-1]["image_to_skin_edited_result"] == KEY


def test_fenced_owner_and_recovery(pipeline):
    run = pipeline
    run.fault = "dead"
    run.go()
    assert run.writes == [KEY] and run.calls == 1
    assert task_group.get_render_to_uv_done(run.db, "example") is None
    assert run.claim(run.db, "example", QUEUE, 3600).begin() == "busy"
    run.db.delete(task_group.stage_task_lock_key("example"))
    run.fault = ""
    run.go()
    assert run.writes == [KEY, "generations/example.png"]
    assert run.calls == 2 and len(run.submitted) == 1 and not run.restored
    assert [m["status"] for m in run.messages()].count("pending_skin") == 1
    assert run.claim(run.db, "example", QUEUE, 3600).begin() == "done:success"


@pytest.mark.parametrize("corrupt", [True, False])
def test_saved_render_cache_missing_or_damaged(pipeline, corrupt):
    run = pipeline
    tasks.save_state(
        "example", provider_task_id="known-id", intermediate_key=KEY,
        intermediate_sha256=hashlib.sha256(run.png).hexdigest(), recovery_phase="inline_uv",
    )
    if corrupt:
        tasks.write_intermediate_cache(
            tasks.get_settings().local_intermediate_cache_dir, KEY, False, run.png + b"modified",
        )
    run.go()
    assert run.source_reads == 0 and not run.submitted and run.restored
    assert run.writes == ["generations/example.png"]
    assert run.messages()[-1]["status"] == "success"


def test_repair_and_lost_receipt(pipeline):
    run = pipeline
    repair = run.claim(run.db, "example", QUEUE, 3600)
    assert repair.begin() == "claimed"
    assert run.claim(run.db, "example", QUEUE, 3600).begin() == "busy"
    assert repair.finish("success", result="one") == "done:success"
    assert repair.finish("failed") == "done:success"
    assert len(run.messages()) == 1


def test_legacy_queued_job_already_owns_render(pipeline, monkeypatch):
    run = pipeline
    run.db.hset("rq:job:generation_example_render_to_uv", "status", "queued")
    seen = []
    monkeypatch.setattr(tasks, "wait_for_render_to_uv", lambda key: seen.append(key) or "done:success")
    run.go()
    assert run.calls == 0 and seen == ["example"]


def test_cancelled_repair_without_upload(pipeline):
    run = pipeline
    run.db.set(task_group.generation_cancellation_key("example"), "1")
    repair = run.claim(run.db, "example", QUEUE, 3600)
    assert repair.begin() == "cancelled"
    assert task_group.get_render_to_uv_done(run.db, "example") == "cancelled"
    assert not run.messages()


def test_saved_intermediate_must_belong_to_job(pipeline):
    run = pipeline
    tasks.save_state(
        "example", provider_task_id="known-id", recovery_phase="inline_uv",
        intermediate_key="real_to_render_intermediate/other.png",
    )
    run.go()
    assert not run.restored and not run.writes and not run.submitted
    assert run.messages()[-1]["status"] == "failed"


@pytest.mark.parametrize("phase", ["inline_uv", "handoff_pending"])
def test_resume_committed_intermediate_after_hard_stop(pipeline, monkeypatch, phase):
    run = pipeline
    tasks.save_state(
        "example", provider_task_id="known-id", intermediate_key=KEY,
        recovery_phase=phase, model_version=MODEL, pipeline_json=json.dumps(PIPELINE),
    )
    job = SimpleNamespace(
        args=("example", False, "original.png", "image/png", "high_"),
        func_name="tasks.submit_real_to_render", retries_left=0,
    )
    continuations = []
    monkeypatch.setattr(tasks, "schedule_poll", lambda *a, **kw: continuations.append(a))
    tasks.real_to_render_job_failure(job, run.db, None, None, None)
    assert len(continuations) == 1
    assert continuations[0][4] == "high_"
    tasks.poll_real_to_render(*continuations[0][:-1], continuations[0][-1].to_payload())
    assert run.source_reads == 0 and not run.submitted and run.restored
    assert run.messages()[-1]["status"] == "success"


@pytest.mark.parametrize("active,ready,expected", [
    (True, True, False), (False, False, False), (False, True, True),
])
def test_local_ready_ignores_busy_sibling(monkeypatch, active, ready, expected):
    settings = SimpleNamespace(provider_base_url="http://test.invalid", image_slot=0)
    client = inline_uv.LocalUV(settings, lambda model: SimpleNamespace(
        warmup=lambda timeout: None, close=lambda: None,
    ), None, MODEL, 0)
    payload = {"ready": True, "pinning": True, "slots": [
        {"index": 0, "ready": ready, "active": active},
        {"index": 1, "ready": True, "active": True},
    ]}
    monkeypatch.setattr(inline_uv.requests.Session, "get", lambda *args, **kwargs: SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: payload,
    ))
    assert client.ready() is expected
