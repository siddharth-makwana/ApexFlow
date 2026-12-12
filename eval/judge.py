"""Free-tier-only judges (Gemini, Groq) for Opik metrics.

Throttles to a fixed requests-per-minute, backs off and retries on 429 (honouring a provider's
"try again in Ns" hint), hard-caps the total number of calls, and aborts the whole run
(os._exit) when the provider reports a daily quota, a wait that backoff will not clear, or
retries run out, instead of skipping cases, continuing, or switching to anything paid.
"""
from __future__ import annotations

import os
import re
import sys
import threading
import time
from typing import Any, Callable

from opik.evaluation.models import LiteLLMChatModel

DAILY_QUOTA = re.compile(
    r"per.?day|daily|PerDay|RequestsPerDay|\(TPD\)|\(RPD\)|exceeded your current quota.*day", re.I
)
RETRY_HINT = re.compile(r"try again in\s+(?:(\d+)h)?(?:(\d+)m(?!s))?(?:(\d+(?:\.\d+)?)s)?", re.I)
MAX_HINT_WAIT = 90.0  # a longer wait is not "backoff will clear it": stop the run


def retry_hint_seconds(text: str) -> float | None:
    m = RETRY_HINT.search(text)
    if not m or not any(m.groups()):
        return None
    h, mi, sec = (float(x) if x else 0.0 for x in m.groups())
    return h * 3600 + mi * 60 + sec


class DailyQuotaExhausted(Exception):
    pass


class FreeTierJudge(LiteLLMChatModel):
    def __init__(
        self,
        model_name: str = "gemini/gemini-3.5-flash-lite",
        provider: str = "Gemini",
        rpm: float = 8.0,
        max_calls: int = 400,
        max_429_retries: int = 6,
        on_daily_quota: Callable[[], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        **kwargs: Any,
    ):
        super().__init__(model_name=model_name, track=False, temperature=0.0, **kwargs)
        self.provider = provider
        self.tokens = 0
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

    def _abort(self) -> None:
        sys.stderr.write(
            f"\nSTOP: {self.provider} FREE quota/rate limit will not clear with backoff. "
            "Not using any paid model. Re-run after it resets, or use --judge ollama/llama3.2:1b.\n"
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
                out = self._raw(**kwargs)
                try:
                    self.tokens += int(out.usage.total_tokens)
                except Exception:  # noqa: BLE001 - usage is only for reporting
                    pass
                return out
            except DailyQuotaExhausted:
                raise
            except Exception as exc:  # litellm.RateLimitError / 429 text
                text = str(exc)
                if "429" not in text and "RateLimit" not in type(exc).__name__ and "quota" not in text.lower():
                    raise
                hint = retry_hint_seconds(text)
                if DAILY_QUOTA.search(text) or (hint is not None and hint > MAX_HINT_WAIT):
                    self._on_daily()
                    raise DailyQuotaExhausted(text[:200])
                if attempt == self._max_429:
                    self._on_daily()  # retries exhausted: stop the run, never skip the case silently
                    raise
                self._sleep(min(MAX_HINT_WAIT, hint + 1.0) if hint is not None else min(60.0, 5.0 * 2**attempt))
        raise RuntimeError("unreachable")


FreeTierGemini = FreeTierJudge  # original name, kept for the tests and old scripts
