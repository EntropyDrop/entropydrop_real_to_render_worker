"""Run the worker's configured semantic stage in the same task group."""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
import sys
import time

import requests
from redis.exceptions import RedisError

from intermediate_cache import read_intermediate_cache, delete_intermediate_cache


log = logging.getLogger("rq.job")


class LocalUV:
    def __init__(self, settings, factory, claim, model, slot):
        self.settings, self.factory, self.claim = settings, factory, claim
        self.model, self.slot = model, slot
        self.last_warning = 0

    @classmethod
    def from_environment(cls, settings):
        # Import only the CPU HTTP adapter. Do not import worker_tasks, which
        # owns a separate queue connection, or start a CUDA context after fork.
        root = Path(os.environ["RENDER_TO_UV_CLIENT_DIR"]).resolve(strict=True)
        if str(root) not in sys.path:
            sys.path.append(str(root))
        import uv_http_runtime
        import uv_claim
        for module in (uv_http_runtime, uv_claim):
            if Path(module.__file__).resolve().parent != root:
                raise RuntimeError("Unexpected UV adapter location")
        model = os.environ["DENSE_UV_HTTP_MODEL"]
        slot = int(os.environ["DENSE_UV_HTTP_SLOT"])
        if settings.image_slot is not None and settings.image_slot != slot:
            raise ValueError("Generation and UV slot must match")
        return cls(settings, uv_http_runtime.HTTPUVRuntime.from_environment,
                   uv_claim.UVClaim, model, slot)

    def ready(self):
        # Fail closed before dequeue. A healthy sibling can keep processing.
        try:
            with requests.Session() as s:
                s.trust_env = False
                h = s.get(self.settings.provider_base_url + "/readyz", timeout=3,
                          allow_redirects=False)
                h.raise_for_status()
                info = h.json()
                target = self.settings.image_slot
                if info.get("ready") is not True:
                    raise RuntimeError("Generation is not ready")
                if target is not None and (not info.get("pinning") or not any(
                        row["index"] == target and row["ready"] and not row.get("active")
                        for row in info["slots"])):
                    raise RuntimeError("Generation slot unavailable")
                if target is None and info.get("active"):
                    raise RuntimeError("Generation device is busy")
            runtime = self.factory(self.model)
            try:
                runtime.warmup(timeout=4)
            finally:
                runtime.close()
            return True
        except Exception as exc:
            if time.monotonic() - self.last_warning >= 30:
                log.warning("Waiting for assigned inference slot %s (%s)",
                            self.slot, type(exc).__name__)
                self.last_warning = time.monotonic()
            return False


def run_inline(*, settings, client, db, token, state, log_id, is_public, model,
               pipeline, key, content, storage, timing, renew, wait):
    """Keep the accepted render across retries and commit the UV result once."""
    claim = client.claim(db, log_id, settings.result_queue_key, settings.state_ttl,
                         stage_token=token)
    retry_key = "real_to_render:state:" + str(log_id)
    timings = dict(uv_slot=client.slot, source_mode="memory", infer_seconds=0.0,
                   upload_seconds=0.0, download_seconds=0.0)
    stage = claim.begin(intermediate=key, model=model,
                        provider_id=state.get("provider_task_id") or "")
    if stage == "busy":
        # A legacy UV worker already owns this task.
        return "queued"
    if stage != "claimed":
        return stage
    attempt = int(state.get("inline_uv_retries") or 0)
    skin = None
    final_key = f"generations/{log_id}.png"
    cache_dir = settings.local_intermediate_cache_dir
    while True:
        renew()
        try:
            if key != f"real_to_render_intermediate/{log_id}.png":
                raise ValueError("Intermediate belongs to a different job")
            if (model != client.model or
                    pipeline.dense_uv_checkpoint_file != model + "/parser.pt" or
                    pipeline.DMR_mappings_dir != model + "/mappings"):
                raise ValueError("UV model or mapping mismatch")
            if content is None:
                started = time.perf_counter()
                content = read_intermediate_cache(
                    cache_dir, key, is_public, ttl_seconds=settings.local_intermediate_cache_ttl)
                timings["source_mode"] = "local_cache"
                digest = state.get("intermediate_sha256")
                if content is None or (digest and hashlib.sha256(content).hexdigest() != digest):
                    content = storage.download(key, is_public)
                    timings["source_mode"] = "s3"
                timings["download_seconds"] += time.perf_counter() - started
            if state.get("intermediate_sha256") and (
                    hashlib.sha256(content).hexdigest() != state["intermediate_sha256"]):
                content = None
                raise ValueError("Saved intermediate digest mismatch")
            if skin is None:
                started = time.perf_counter()
                runtime = client.factory(model)
                try:
                    skin = runtime.infer_png(content)
                finally:
                    runtime.close()
                timings["infer_seconds"] += time.perf_counter() - started
            status = claim.check()
            if status == "cancelled":
                return claim.finish("cancelled")
            if status != "claimed":
                return status
            started = time.perf_counter()
            storage.upload_png(final_key, skin, is_public)
            timings["upload_seconds"] += time.perf_counter() - started
            break
        except RedisError:
            # Redis owns retry, cancellation and idempotency. An outage here
            # must never spend a new image generation attempt or send a refund.
            raise
        except Exception as exc:
            log.warning("UV attempt %d on slot %d failed (%s)", attempt + 1,
                        client.slot, type(exc).__name__)
            if attempt >= settings.render_to_uv_retry_max:
                return claim.finish("failed", model_version=model,
                                    image_to_skin_edited_result=key,
                                    error_msg="Skin extraction failed. Please try again.")
            delay = settings.render_to_uv_retry_intervals[
                min(attempt, len(settings.render_to_uv_retry_intervals) - 1)]
            attempt += 1
            db.hset(retry_key, "inline_uv_retries", str(attempt))
            if not wait(log_id, delay):
                return claim.finish("cancelled")
            status = claim.check()
            if status == "cancelled":
                return claim.finish("cancelled")
            if status != "claimed":
                return status
    # Never fold a lost acknowledgement into the inference retry budget.
    outcome = claim.finish("success", model_version=model,
                           image_to_skin_edited_result=key, result=final_key)
    if outcome == "done:success":
        delete_intermediate_cache(cache_dir, key, is_public)
    timing.update({k: round(v, 3) if isinstance(v, float) else v for k, v in timings.items()})
    timing["retries"] = attempt
    return outcome
