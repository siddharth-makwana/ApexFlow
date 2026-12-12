"""Free-tier-only Gemini judge for Opik metrics.

Throttles to a fixed requests-per-minute, backs off and retries on 429, hard-caps the total
number of calls, and aborts the whole run (os._exit) the moment Google reports the *daily*
free quota is used up, instead of continuing or switching to anything paid.
"""
from __future__ import annotations

import os
import re
import sys
import threading
import time
from typing import Any, Callable

from opik.evaluation.models import LiteLLMChatModel

DAILY_QUOTA = re.compile(r"per.?day|daily|PerDay|RequestsPerDay|exceeded your current quota.*day", re.I)


class DailyQuotaExhausted(Exception):
    pass


class FreeTierGemini(LiteLLMChatModel):
    def __init__(
        self,
        model_name: str = "gemini/gemini-3.5-flash-lite",
        rpm: float = 8.0,
        max_calls: int = 400,
        max_429_retries: int = 6,
        on_daily_quota: Callable[[], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        **kwargs: Any,
    ):
        super().__init__(model_name=model_name, track=False, temperature=0.0, **kwargs)
        self._min_interval = 60.0 / rpm
        self._max_calls, self._max_429 = max_calls, max_429_retries
        self._on_daily = on_daily_quota or self._abort
        self._sleep, self._clock = sleep, clock
        self._lock = threading.Lock()
        self._last = -1e9
        self.calls = 0
        # Opik sets _litellm_completion as an instance attribute, so wrap it rather than override.
        self._raw = self._litellm_completion
        self._litellm_completion = self._guarded

    @staticmethod
    def _abort() -> None:
        sys.stderr.write(
            "\nSTOP: Gemini daily FREE quota is exhausted. Not using any paid model. "
            "Re-run after the quota resets, or use --judge ollama/llama3.2:1b.\n"
        )
        sys.stderr.flush()
        os._exit(3)

    def _wait_turn(self) -> None:
        with self._lock:
            if self.calls >= self._max_calls:
                raise DailyQuotaExhausted(f"judge call budget of {self._max_calls} reached")
            gap = self._min_interval - (self._clock() - self._last)
            if gap > 0:
                self._sleep(gap)
            self._last = self._clock()
            self.calls += 1

    def _guarded(self, **kwargs: Any) -> Any:
        for attempt in range(self._max_429 + 1):
            self._wait_turn()
            try:
                return self._raw(**kwargs)
            except DailyQuotaExhausted:
                raise
            except Exception as exc:  # litellm.RateLimitError / 429 text
                text = str(exc)
                if "429" not in text and "RateLimit" not in type(exc).__name__ and "quota" not in text.lower():
                    raise
                if DAILY_QUOTA.search(text):
                    self._on_daily()
                    raise DailyQuotaExhausted(text[:200])
                if attempt == self._max_429:
                    raise
                self._sleep(min(60.0, 5.0 * 2**attempt))
        raise RuntimeError("unreachable")
