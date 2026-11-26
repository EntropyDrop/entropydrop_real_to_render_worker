"""Best-effort same-host cache for Stage 1 -> Stage 2 intermediate PNGs.

Stage 1 still uploads the intermediate render to S3 for frontend previews,
auditing, and cross-host recovery; writing a copy to a shared local directory
lets a co-located Stage 2 UV worker read the exact bytes in ~1 ms instead of
re-downloading them across WAN/proxy from S3.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import time


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DEFAULT_CACHE_TTL_SECONDS = 3600


def cache_path(cache_dir: str | Path, key: str, is_public: bool) -> Path:
    scope = "public" if is_public else "private"
    digest = hashlib.sha256(f"{scope}:{key}".encode("utf-8")).hexdigest()
    return Path(cache_dir) / f"{digest}.png"


def prune_expired_cache(
    cache_dir: str | Path,
    ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
    now_ts: float | None = None,
) -> int:
    """Remove expired cache files best-effort so disk usage stays bounded."""
    if ttl_seconds <= 0:
        return 0
    root = Path(cache_dir)
    if not root.is_dir():
        return 0
    cutoff = (time.time() if now_ts is None else now_ts) - ttl_seconds
    removed = 0
    try:
        for entry in root.iterdir():
            if not entry.is_file():
                continue
            if not (entry.name.endswith(".png") or entry.name.endswith(".tmp")):
                continue
            try:
                if entry.stat().st_mtime < cutoff:
                    entry.unlink(missing_ok=True)
                    removed += 1
            except OSError:
                continue
    except OSError:
        return removed
    return removed


def write_intermediate_cache(
    cache_dir: str | Path | None,
    key: str,
    is_public: bool,
    content: bytes,
    ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
) -> Path | None:
    """Atomically cache a validated intermediate PNG on local disk."""
    if not cache_dir or not key or not content or not content.startswith(PNG_SIGNATURE):
        return None
    try:
        root = Path(cache_dir)
        root.mkdir(parents=True, exist_ok=True)
        target = cache_path(root, key, is_public)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        tmp.write_bytes(content)
        os.replace(tmp, target)
        prune_expired_cache(root, ttl_seconds=ttl_seconds)
        return target
    except OSError:
        return None


def read_intermediate_cache(
    cache_dir: str | Path | None,
    key: str,
    is_public: bool,
    ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
    now_ts: float | None = None,
) -> bytes | None:
    """Return cached PNG bytes if present, fresh, and valid; else None."""
    if not cache_dir or not key:
        return None
    try:
        target = cache_path(cache_dir, key, is_public)
        stat = target.stat()
        if stat.st_size <= len(PNG_SIGNATURE):
            return None
        if ttl_seconds > 0:
            age = (time.time() if now_ts is None else now_ts) - stat.st_mtime
            if age > ttl_seconds:
                target.unlink(missing_ok=True)
                return None
        content = target.read_bytes()
        if not content.startswith(PNG_SIGNATURE):
            return None
        return content
    except OSError:
        return None


def delete_intermediate_cache(
    cache_dir: str | Path | None,
    key: str,
    is_public: bool,
) -> None:
    """Remove a cached intermediate PNG once Stage 2 has finished using it."""
    if not cache_dir or not key:
        return
    try:
        cache_path(cache_dir, key, is_public).unlink(missing_ok=True)
    except OSError:
        pass
