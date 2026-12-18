"""Bounded, short-TTL in-memory micro-cache for read-heavy feed and impact endpoints."""

from __future__ import annotations

import time
from typing import Any


class MicroTTLCache:
    """Thread-safe-enough bounded dict cache invalidated immediately on writes."""

    def __init__(self, ttl_seconds: float = 2.0, max_entries: int = 64) -> None:
        self._ttl = ttl_seconds
        self._max_entries = max_entries
        self._store: dict[str, tuple[float, Any]] = {}

    def get(self, key: str) -> Any | None:
        item = self._store.get(key)
        if item is None:
            return None
        expires_at, val = item
        if time.monotonic() > expires_at:
            self._store.pop(key, None)
            return None
        return val

    def set(self, key: str, value: Any) -> None:
        if len(self._store) >= self._max_entries:
            self._store.clear()
        self._store[key] = (time.monotonic() + self._ttl, value)

    def clear(self) -> None:
        self._store.clear()


read_cache = MicroTTLCache(ttl_seconds=2.0, max_entries=64)
