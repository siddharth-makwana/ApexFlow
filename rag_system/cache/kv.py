"""Tiny string key-value stores with TTL: in-process LRU (dev, tests, fallback) and Redis (shared, persistent)."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Callable, Optional

from loguru import logger

try:
    from redis.exceptions import RedisError
except Exception:  # noqa: BLE001
    class RedisError(Exception):  # type: ignore[no-redef]
        pass


class MemoryKV:
    def __init__(self, max_items: int = 5000, clock: Callable[[], float] = time.time):
        self._d: "OrderedDict[str, tuple[float, str]]" = OrderedDict()
        self._max, self._clock = max_items, clock
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[str]:
        with self._lock:
            item = self._d.get(key)
            if item is None:
                return None
            if item[0] < self._clock():
                del self._d[key]
                return None
            self._d.move_to_end(key)
            return item[1]

    def set(self, key: str, value: str, ttl: int) -> None:
        with self._lock:
            self._d[key] = (self._clock() + ttl, value)
            self._d.move_to_end(key)
            while len(self._d) > self._max:
                self._d.popitem(last=False)

    def delete(self, key: str) -> None:
        with self._lock:
            self._d.pop(key, None)

    def __len__(self) -> int:
        return len(self._d)


class RedisKV:
    """Redis with a memory fallback: a Redis error never breaks a request, it just misses (caches are optional)."""

    def __init__(self, client, prefix: str = "apexflow:cache:", fallback: Optional[MemoryKV] = None):
        self._r, self._p = client, prefix
        self._fallback = fallback if fallback is not None else MemoryKV()

    def get(self, key: str) -> Optional[str]:
        try:
            return self._r.get(self._p + key)
        except RedisError as exc:
            logger.warning("cache get failed ({}); using local copy", exc)
            return self._fallback.get(key)

    def set(self, key: str, value: str, ttl: int) -> None:
        try:
            self._r.set(self._p + key, value, ex=ttl)
        except RedisError as exc:
            logger.warning("cache set failed ({}); keeping a local copy", exc)
            self._fallback.set(key, value, ttl)

    def delete(self, key: str) -> None:
        try:
            self._r.delete(self._p + key)
        except RedisError:
            pass
        self._fallback.delete(key)
