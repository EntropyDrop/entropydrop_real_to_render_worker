import logging
import time
from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError

import intermediate_cache
import run_worker
import storage


def test_configures_explicit_proxy_for_s3(monkeypatch):
    captured = {}

    def fake_client(service_name, **kwargs):
        captured["service_name"] = service_name
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(storage.boto3, "client", fake_client)

    storage.ObjectStorage(
        access_key_id="access",
        secret_access_key="secret",
        region="us-east-2",
        public_bucket="public",
        private_bucket="private",
        proxy_url="http://proxy:9100",
    )

    assert captured["service_name"] == "s3"
    assert captured["config"].proxies == {
        "http": "http://proxy:9100",
        "https": "http://proxy:9100",
    }
    assert captured["config"].retries["total_max_attempts"] == 3


def test_multi_route_failover_falls_back_from_primary_proxy_to_direct(monkeypatch):
    clients = {}

    class FakeClient:
        def __init__(self, label):
            self.label = label
            self.calls = []

        def get_object(self, Bucket, Key):
            self.calls.append((Bucket, Key))
            if self.label == "http://127.0.0.1:19100":
                raise RuntimeError("primary proxy timeout")
            return {"Body": SimpleNamespace(read=lambda: b"payload")}

    def fake_client(service_name, **kwargs):
        proxies = kwargs["config"].proxies or {}
        label = proxies.get("https") or "direct"
        client = FakeClient(label)
        clients[label] = client
        return client

    monkeypatch.setattr(storage.boto3, "client", fake_client)

    store = storage.ObjectStorage(
        access_key_id="access",
        secret_access_key="secret",
        region="us-east-2",
        public_bucket="public",
        private_bucket="private",
        proxy_urls=("http://127.0.0.1:19100", None, "http://127.0.0.1:9100"),
    )

    assert store.download("uploads/a.png", True) == b"payload"
    assert store.last_route == "direct"
    assert len(clients["http://127.0.0.1:19100"].calls) == 1
    assert len(clients["direct"].calls) == 1
    assert len(clients["http://127.0.0.1:9100"].calls) == 0


def test_direct_not_found_does_not_fall_back_to_proxy(monkeypatch):
    calls = []

    class NotFoundClient:
        def __init__(self, label):
            self.label = label

        def get_object(self, Bucket, Key):
            calls.append(self.label)
            raise ClientError(
                {
                    "Error": {"Code": "NoSuchKey", "Message": "Not found"},
                    "ResponseMetadata": {"HTTPStatusCode": 404},
                },
                "GetObject",
            )

    def fake_client(service_name, **kwargs):
        proxies = kwargs["config"].proxies or {}
        label = proxies.get("https") or "direct"
        return NotFoundClient(label)

    monkeypatch.setattr(storage.boto3, "client", fake_client)
    store = storage.ObjectStorage(
        access_key_id="access",
        secret_access_key="secret",
        region="us-east-2",
        public_bucket="public",
        private_bucket="private",
        proxy_urls=(None, "http://127.0.0.1:9100"),
    )

    with pytest.raises(ClientError):
        store.download("uploads/missing.png", True)
    assert calls == ["direct"]


def test_intermediate_cache_round_trip_ttl_and_cleanup(tmp_path):
    png_bytes = intermediate_cache.PNG_SIGNATURE + b"fake-png-data"
    written = intermediate_cache.write_intermediate_cache(
        tmp_path,
        "real_to_render_intermediate/ABC.png",
        True,
        png_bytes,
        ttl_seconds=60,
    )
    assert written is not None and written.is_file()

    assert (
        intermediate_cache.read_intermediate_cache(
            tmp_path,
            "real_to_render_intermediate/ABC.png",
            True,
            ttl_seconds=60,
        )
        == png_bytes
    )
    # Scope isolation (private vs public).
    assert (
        intermediate_cache.read_intermediate_cache(
            tmp_path,
            "real_to_render_intermediate/ABC.png",
            False,
            ttl_seconds=60,
        )
        is None
    )
    # Expired entry is skipped and unlinked.
    assert (
        intermediate_cache.read_intermediate_cache(
            tmp_path,
            "real_to_render_intermediate/ABC.png",
            True,
            ttl_seconds=60,
            now_ts=time.time() + 120,
        )
        is None
    )
    assert not written.exists()

    # Non-PNG content is rejected.
    assert (
        intermediate_cache.write_intermediate_cache(
            tmp_path, "real_to_render_intermediate/BAD.png", True, b"not-a-png"
        )
        is None
    )


def test_configure_job_logging_is_idempotent():
    job_logger = logging.getLogger("rq.job")
    old_handlers = list(job_logger.handlers)
    try:
        job_logger.handlers.clear()
        run_worker.configure_job_logging()
        assert job_logger.level == logging.INFO
        assert len(job_logger.handlers) == 1
        assert job_logger.propagate is False
        run_worker.configure_job_logging()
        assert len(job_logger.handlers) == 1
    finally:
        job_logger.handlers[:] = old_handlers
