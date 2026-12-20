import json
from types import SimpleNamespace

import pytest

import tasks
from provider_routes import routes


@pytest.fixture
def nodes(monkeypatch):
    routes.cache_clear()
    tasks.provider_client.cache_clear()
    monkeypatch.setenv("IMAGE_API_NODE", "second")
    monkeypatch.setenv("IMAGE_API_LEGACY_NODE", "first")
    monkeypatch.setenv("IMAGE_API_PEERS", json.dumps({
        "first": {"base_url": "http://first.test:80", "api_key": "first-credential"}
    }))
    monkeypatch.setattr(tasks, "get_settings", lambda: SimpleNamespace(
        provider_base_url="http://second.test:80", provider_api_key="second-credential",
        provider_connect_timeout=3, provider_read_timeout=3, image_download_timeout=3,
        outbound_http_proxy=None, provider_use_proxy=False, image_download_direct_fallback=True,
    ))
    yield
    tasks.provider_client.cache_clear()
    routes.cache_clear()


def test_resumed_submission_is_bound_to_provider(nodes):
    assert tasks.provider_client("any").base_url == "http://second.test:80"
    here = tasks.accepted_client("any", {"provider_node": "second"})
    assert here is tasks.provider_client("any")
    peer = tasks.accepted_client("any", {"provider_node": "first"})
    assert peer.base_url == "http://first.test:80"
    assert peer.headers["Authorization"] == "Bearer first-credential"
    assert here.headers["Authorization"] == "Bearer second-credential"
    assert tasks.accepted_client("any", {}) is peer
    assert "first-credential" not in repr(routes())


@pytest.mark.parametrize("name", ["not-configured", "https://untrusted.invalid", "../", "node:81"])
def test_unknown_provider_fails_closed(nodes, name):
    with pytest.raises(ValueError):
        tasks.accepted_client("any", {"provider_node": name})


@pytest.mark.parametrize("config", ["{}", "[]", "not json",
    '{"first":{"base_url":"file:///tmp/x","api_key":"test"}}',
    '{"first":{"base_url":"http://a:b@server","api_key":"test"}}'])
def test_invalid_routes_rejected_at_startup(nodes, monkeypatch, config):
    monkeypatch.setenv("IMAGE_API_PEERS", config)
    with pytest.raises(ValueError):
        routes()
