"""Associate submitted IDs with configured providers across workers.

Only opaque provider names enter Redis. Endpoints and authentication always
come from the local deployment, never from a job, a URL or a Redis value.
"""
from dataclasses import dataclass, field
from functools import lru_cache
import json
import os
import re
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    api_key: str = field(repr=False)


@dataclass(frozen=True)
class Routes:
    local: str
    legacy: str
    peers: dict[str, Endpoint]

    def endpoint(self, name: str) -> Endpoint | None:
        name = name or self.legacy
        if name == self.local:
            return None
        if name not in self.peers:
            raise ValueError("Unknown provider route for accepted task")
        return self.peers[name]


@lru_cache(maxsize=1)
def routes() -> Routes:
    local = os.getenv("IMAGE_API_NODE", "default").strip()
    legacy = os.getenv("IMAGE_API_LEGACY_NODE", "default").strip()
    try:
        raw = json.loads(os.getenv("IMAGE_API_PEERS", "{}"))
    except ValueError:
        raise ValueError("Invalid IMAGE_API_PEERS JSON") from None
    if not isinstance(raw, dict):
        raise ValueError("Expected a provider mapping")
    for node in [local, legacy, *raw]:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", node):
            raise ValueError("Invalid image provider node name")
    if local in raw or (legacy != local and legacy not in raw):
        raise ValueError("Duplicate local node or missing legacy provider")
    peers = {}
    for name, config in raw.items():
        if not isinstance(config, dict):
            raise ValueError("Expected provider configuration")
        base = config.get("base_url")
        key = config.get("api_key")
        if not isinstance(base, str) or not isinstance(key, str) or not key.strip():
            raise ValueError("Missing provider settings")
        parsed = urlsplit(base)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname
                or parsed.username is not None or parsed.password is not None
                or parsed.query or parsed.fragment):
            raise ValueError("Invalid peer URL")
        peers[name] = Endpoint(base.rstrip("/"), key)
    return Routes(local, legacy, peers)
