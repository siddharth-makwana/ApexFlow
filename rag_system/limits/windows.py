"""Sliding-window rate limiting with two interchangeable backends: Redis (shared across processes, atomic Lua
script) and in-process memory (dev, tests, and the fallback when Redis is down for non-cloud traffic)."""
from __future__ import annotations

import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict


@dataclass
class Decision:
    allowed: bool
    remaining: int
    retry_after: int  # seconds until a slot frees (when blocked) / until the window is empty (when allowed)


# KEYS[1] sorted set of request timestamps (ms). ARGV: now_ms, window_ms, limit, unique member.
# Everything happens in one script so concurrent workers cannot both take the last slot.
SLIDING_WINDOW_LUA = """
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
redis.call('ZREMRANGEBYSCORE', KEYS[1], 0, now - window)
local count = redis.call('ZCARD', KEYS[1])
if count >= limit then
  local oldest = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
  local wait = math.ceil((tonumber(oldest[2]) + window - now) / 1000)
  if wait < 1 then wait = 1 end
  return {0, 0, wait}
end
redis.call('ZADD', KEYS[1], now, ARGV[4])
redis.call('PEXPIRE', KEYS[1], window)
return {1, limit - count - 1, math.ceil(window / 1000)}
"""


class MemoryWindow:
    def __init__(self, clock: Callable[[], float] = time.time):
        self._clock = clock
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, limit: int, window_seconds: int) -> Decision:
        now = self._clock()
        with self._lock:
            q = self._hits[key]
            while q and q[0] <= now - window_seconds:
                q.popleft()
            if len(q) >= limit:
                return Decision(False, 0, max(1, int(window_seconds - (now - q[0]) + 0.999)))
            q.append(now)
            return Decision(True, limit - len(q), window_seconds)


class RedisWindow:
    def __init__(self, client, prefix: str = "apexflow:rl:", clock: Callable[[], float] = time.time):
        self._r, self._prefix, self._clock = client, prefix, clock
        self._script = client.register_script(SLIDING_WINDOW_LUA)

    def allow(self, key: str, limit: int, window_seconds: int) -> Decision:
        now_ms = int(self._clock() * 1000)
        ok, remaining, retry = self._script(
            keys=[self._prefix + key], args=[now_ms, window_seconds * 1000, limit, f"{now_ms}-{uuid.uuid4().hex[:8]}"]
        )
        return Decision(bool(ok), int(remaining), int(retry))
