"""Chat rate limits and the free-tier quota budget.

  * per user and per IP sliding windows, stricter for cloud models (they spend a free quota);
  * a global requests-per-minute guard under the provider's own limit (Groq free: 30/min);
  * a per-user and a global daily budget of cloud calls (Groq free: 1,000/day, we stop at a lower number);
  * cloud traffic FAILS CLOSED if Redis is unreachable; local-model and general traffic falls back to memory.
Blocked requests carry Retry-After."""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

from loguru import logger

from rag_system import metrics
from rag_system.limits.windows import Decision, MemoryWindow, RedisWindow

try:  # redis is a runtime dependency but tests may run without a server
    from redis.exceptions import RedisError
except Exception:  # noqa: BLE001
    class RedisError(Exception):  # type: ignore[no-redef]
        pass


class QuotaExceeded(Exception):
    """Raised by the chat service when the free cloud budget refuses a call; carries the Verdict."""

    def __init__(self, verdict: "Verdict"):
        super().__init__(verdict.message)
        self.verdict = verdict


@dataclass
class Verdict:
    allowed: bool
    retry_after: int = 0
    scope: str = ""  # which limit fired: ip | user | global | daily_user | daily_global | backend
    message: str = ""


OK = Verdict(True)


def seconds_to_utc_midnight(now: Optional[datetime] = None) -> int:
    now = now or datetime.now(timezone.utc)
    nxt = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1, int((nxt - now).total_seconds()))


class LimitService:
    def __init__(self, settings, redis_client=None, clock: Callable[[], float] = time.time):
        self.s = settings
        self.redis = redis_client
        self._clock = clock
        self.memory = MemoryWindow(clock)
        self._counters: dict = {}
        self.backend = RedisWindow(redis_client, clock=clock) if redis_client is not None else self.memory

    # -- low level ---------------------------------------------------------
    def _allow(self, key: str, limit: int, window: int, *, critical: bool) -> Decision:
        """critical=True (cloud) fails closed when Redis errors; otherwise falls back to the in-process window."""
        try:
            return self.backend.allow(key, limit, window)
        except RedisError as exc:
            logger.error("rate limiter backend error: {}", exc)
            if critical:
                return Decision(False, 0, 5)
            return self.memory.allow(key, limit, window)

    def window(self, key: str, limit: int, seconds: int, *, critical: bool = False) -> Decision:
        return self._allow(key, limit, seconds, critical=critical)

    # -- policies ----------------------------------------------------------
    def check_api(self, ip: str) -> Verdict:
        """Generic per-IP guard for every /api request."""
        d = self._allow(f"api:ip:{ip}", self.s.rate_limit_requests_per_minute, 60, critical=False)
        if not d.allowed:
            return self._block("ip", "api", d.retry_after, "Too many requests from this address")
        return OK

    def check_rate(self, user_id: Optional[str], ip: str, cloud: bool) -> Verdict:
        """Per-user and per-IP windows for a chat request. Applied to every request, cache hit or not."""
        tier = "cloud" if cloud else "local"
        per_user = self.s.chat_cloud_per_user_per_minute if cloud else self.s.chat_local_per_user_per_minute
        per_ip = self.s.chat_cloud_per_ip_per_minute if cloud else self.s.chat_local_per_ip_per_minute
        for scope, key, limit in (("ip", f"chat:{tier}:ip:{ip}", per_ip),
                                  ("user", f"chat:{tier}:user:{user_id}", per_user)):
            if scope == "user" and not user_id:
                continue
            d = self._allow(key, limit, 60, critical=cloud)
            if not d.allowed:
                return self._block(scope, tier, d.retry_after, "Too many questions, slow down a little")
        return OK

    def spend_cloud(self, user_id: Optional[str]) -> Verdict:
        """Called right before a cloud model is actually called (so cache hits cost nothing): the provider's
        per-minute guard, then the per-user and global daily budgets."""
        tier = "cloud"
        d = self._allow("chat:cloud:global", self.s.cloud_global_per_minute, 60, critical=True)
        if not d.allowed:
            return self._block("global", tier, d.retry_after, "The demo is busy right now, try again in a moment")
        now = datetime.fromtimestamp(self._clock(), timezone.utc)
        day, left = now.strftime("%Y%m%d"), seconds_to_utc_midnight(now)
        if user_id and self._daily(f"daily:user:{user_id}:{day}", self.s.cloud_daily_per_user, left) is not None:
            return self._block("daily_user", tier, left, "You have used today's share of the free model quota; "
                               "try again tomorrow, or run ApexFlow yourself to use the local model")
        if self._daily(f"daily:global:{day}", self.s.cloud_daily_budget, left, gauge=True) is not None:
            if user_id:
                self._refund(f"daily:user:{user_id}:{day}")  # the user was not served, so it is not theirs to pay
            return self._block("daily_global", tier, left, "The demo's free model quota for today is used up; "
                               "it resets at 00:00 UTC. You can run ApexFlow yourself with a local model")
        return OK

    def _daily(self, key: str, budget: int, ttl: int, gauge: bool = False) -> Optional[int]:
        """Count one call against a daily budget. Returns None while within budget, else the overshoot."""
        try:
            if self.redis is not None:
                n = self.redis.incr("apexflow:" + key)
                if n == 1:
                    self.redis.expire("apexflow:" + key, ttl + 3600)
            else:
                n = self.memory_counter(key)
        except RedisError as exc:
            logger.error("daily budget backend error: {}", exc)
            return 1  # fail closed: cloud calls cost a free quota we cannot count
        if gauge:
            metrics.QUOTA_USED.set(min(n, budget))
        if n > budget:
            if self.redis is not None:
                try:
                    self.redis.decr("apexflow:" + key)  # a refused call must not eat budget
                except RedisError:
                    pass
            else:
                self._counters[key] -= 1
            return n - budget
        return None

    def _refund(self, key: str) -> None:
        try:
            if self.redis is not None:
                self.redis.decr("apexflow:" + key)
            else:
                self._counters[key] = self._counters.get(key, 1) - 1
        except RedisError:
            pass

    def memory_counter(self, key: str) -> int:
        self._counters[key] = self._counters.get(key, 0) + 1
        return self._counters[key]

    @staticmethod
    def _block(scope: str, tier: str, retry_after: int, message: str) -> Verdict:
        metrics.RATE_LIMITED.labels(scope=scope, tier=tier).inc()
        return Verdict(False, retry_after, scope, message)
