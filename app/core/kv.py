"""A small key-value store for caches and counters: Redis when it is configured, memory otherwise.

If Redis is configured but cannot be reached, calls quietly use memory instead and Redis is tried
again after a short pause. A cache outage must never stop the help desk from answering.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Protocol

log = logging.getLogger(__name__)

PREFIX = "smartdesk:"
RETRY_AFTER_SECONDS = 30.0


class KV(Protocol):
    def get(self, key: str) -> str | None: ...

    def set(self, key: str, value: str, ttl: float) -> None: ...

    def incr(self, key: str, ttl: float, amount: int = 1) -> int:
        """Add to a counter and return the new value. The counter expires `ttl` seconds after it
        was first created."""
        ...


class MemoryKV:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._data: dict[str, tuple[float, str]] = {}  # key -> (expires at, value)
        self._lock = threading.Lock()

    def _live(self, key: str) -> str | None:
        entry = self._data.get(key)
        if entry and entry[0] > self._clock():
            return entry[1]
        self._data.pop(key, None)
        return None

    def get(self, key: str) -> str | None:
        with self._lock:
            return self._live(key)

    def set(self, key: str, value: str, ttl: float) -> None:
        with self._lock:
            self._data[key] = (self._clock() + ttl, value)
            if len(self._data) > 10_000:  # a safety limit; expired entries go first
                for stale in [k for k in self._data if self._live(k) is None][:1000]:
                    self._data.pop(stale, None)

    def incr(self, key: str, ttl: float, amount: int = 1) -> int:
        with self._lock:
            current = self._live(key)
            expires = self._data[key][0] if current is not None else self._clock() + ttl
            total = int(current or 0) + amount
            self._data[key] = (expires, str(total))
            return total


class RedisKV:
    def __init__(self, url: str, client: object | None = None) -> None:
        if client is None:
            import redis

            client = redis.Redis.from_url(
                url, decode_responses=True, socket_timeout=3, socket_connect_timeout=3
            )
        self._redis = client

    def get(self, key: str) -> str | None:
        return self._redis.get(PREFIX + key)

    def set(self, key: str, value: str, ttl: float) -> None:
        self._redis.set(PREFIX + key, value, ex=max(1, int(ttl)))

    def incr(self, key: str, ttl: float, amount: int = 1) -> int:
        total = int(self._redis.incrby(PREFIX + key, amount))
        if total == amount:  # just created
            self._redis.expire(PREFIX + key, max(1, int(ttl)))
        return total

    def ping(self) -> bool:
        return bool(self._redis.ping())


class ResilientKV:
    """Use `primary`; if it fails, use `fallback` until the primary has had time to recover."""

    def __init__(
        self,
        primary: KV,
        fallback: KV,
        clock: Callable[[], float] = time.monotonic,
        retry_after: float = RETRY_AFTER_SECONDS,
    ) -> None:
        self._primary, self._fallback = primary, fallback
        self._clock, self._retry_after = clock, retry_after
        self._down_until = 0.0

    def _call(self, name: str, *args, **kwargs):
        if self._clock() >= self._down_until:
            try:
                return getattr(self._primary, name)(*args, **kwargs)
            except Exception as error:  # Redis errors, timeouts, DNS failures
                self._down_until = self._clock() + self._retry_after
                log.warning("Redis is unavailable, using memory for now (%s)", type(error).__name__)
        return getattr(self._fallback, name)(*args, **kwargs)

    def get(self, key: str) -> str | None:
        return self._call("get", key)

    def set(self, key: str, value: str, ttl: float) -> None:
        self._call("set", key, value, ttl)

    def incr(self, key: str, ttl: float, amount: int = 1) -> int:
        return self._call("incr", key, ttl, amount)


def open_kv(redis_url: str = "") -> KV:
    if not redis_url:
        return MemoryKV()
    return ResilientKV(RedisKV(redis_url), MemoryKV())
