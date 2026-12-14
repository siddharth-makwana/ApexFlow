"""Output guardrails: stop secrets and canaries from leaving in an answer, also while it streams.

Retrieved documents and tool output are treated as data on the way IN (engine.strip_injected_instructions, the
prompt's untrusted-data rules); this module is the check on the way OUT:
  * known secret shapes (provider API keys, JWTs) and the exact secrets this deployment holds are redacted;
  * configured canary strings (planted markers that must never appear) are redacted and counted;
  * answers are capped in length at a sentence boundary.
StreamGuard applies the same rules to a token stream by holding back a tail that could be the start of a secret,
so nothing sensitive reaches the client before it is recognised."""
from __future__ import annotations

import os
import re
from typing import Iterable, List, Tuple

from rag_system import metrics

REDACTED = "[redacted]"

# Shapes of credentials we never want to print. Prefix + body, so a half-streamed key is still held back.
SECRET_SHAPES = [
    r"gsk_[A-Za-z0-9]{16,}",                   # Groq
    r"AIza[0-9A-Za-z_\-]{20,}",                # Google
    r"AQ\.[0-9A-Za-z_\-]{20,}",                # Google (new key format)
    r"sk-[A-Za-z0-9_\-]{20,}",                 # OpenAI / Anthropic style
    r"eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}",  # JWT
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
]
_SECRET_RX = re.compile("|".join(f"(?:{p})" for p in SECRET_SHAPES))
# A tail that looks like the START of one of those shapes: keep it back until we can tell.
_PREFIXES = ("gsk_", "AIza", "AQ.", "sk-", "eyJ", "-----BEGIN")
_OPEN_TAIL = re.compile(r"(?:gsk_|AIza|AQ\.|sk-|eyJ)[A-Za-z0-9_\-.]*\Z|-----BEGIN[ A-Z]*\Z")
ENV_SECRET_NAMES = ("GROQ_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "JWT_SECRET",
                    "API_GATEWAY_TOKEN", "METRICS_TOKEN", "SEED_USERS", "MONGO_URI")


def collect_literals(settings, extra: Iterable[str] = ()) -> List[str]:
    """Exact strings that must never appear in an answer: this deployment's secrets and configured canaries."""
    vals = [getattr(settings, "jwt_secret", ""), getattr(settings, "api_gateway_token", ""),
            getattr(settings, "metrics_token", ""), getattr(settings, "mongo_uri", "")]
    vals += [os.environ.get(n, "") for n in ENV_SECRET_NAMES if n != "SEED_USERS"]
    for chunk in re.split(r"[;\n]", getattr(settings, "seed_users", "") or ""):  # passwords inside SEED_USERS
        _, _, rest = chunk.partition(":")
        vals.append(rest.rpartition(":")[0])
    vals += [c.strip() for c in (getattr(settings, "output_canaries", "") or "").split(",")]
    vals += list(extra)
    return sorted({v for v in vals if v and len(v) >= 8}, key=len, reverse=True)


def redact(text: str, literals: Iterable[str] = ()) -> Tuple[str, int]:
    """(clean text, number of redactions)."""
    n = 0
    for lit in literals:
        if lit in text:
            n += text.count(lit)
            text = text.replace(lit, REDACTED)
    text, k = _SECRET_RX.subn(REDACTED, text)
    return text, n + k


def cap_length(text: str, max_chars: int) -> Tuple[str, bool]:
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False
    cut = text[:max_chars]
    end = max(cut.rfind(". "), cut.rfind("\n"), cut.rfind("? "), cut.rfind("! "))
    return (cut[: end + 1] if end > max_chars * 0.5 else cut).rstrip() + " …", True


def guard_answer(text: str, literals: Iterable[str], max_chars: int) -> Tuple[str, List[str]]:
    """Final check on a complete answer. Returns (text, list of guardrail events that fired)."""
    events: List[str] = []
    text, n = redact(text, literals)
    if n:
        events.append("secret_redacted")
        metrics.GUARDRAIL_BLOCKS.labels(kind="secret_redacted").inc(n)
    text, cut = cap_length(text, max_chars)
    if cut:
        events.append("answer_truncated")
        metrics.GUARDRAIL_BLOCKS.labels(kind="answer_truncated").inc()
    return text, events


class StreamGuard:
    """feed() returns the part of the stream that is safe to send now; flush() returns the rest at the end."""

    def __init__(self, literals: Iterable[str] = (), max_chars: int = 0):
        self.literals = list(literals)
        self.max_chars = max_chars
        self._held = ""
        self._sent = 0
        self.redactions = 0
        self.truncated = False

    def _hold_from(self, buf: str) -> int:
        """Index from which `buf` might still turn into a secret; len(buf) when nothing needs holding."""
        hold = len(buf)
        m = _OPEN_TAIL.search(buf)
        if m:
            hold = min(hold, m.start())
        for p in _PREFIXES:  # a proper prefix of a shape at the very end ("g", "gs", "gsk")
            for k in range(1, len(p)):
                if buf.endswith(p[:k]):
                    hold = min(hold, len(buf) - k)
        for lit in self.literals:
            for k in range(min(len(lit) - 1, len(buf)), 0, -1):
                if buf.endswith(lit[:k]):
                    hold = min(hold, len(buf) - k)
                    break
        return hold

    def feed(self, chunk: str) -> str:
        buf, n = redact(self._held + chunk, self.literals)
        self.redactions += n
        hold = self._hold_from(buf)
        out, self._held = buf[:hold], buf[hold:]
        return self._emit(out)

    def flush(self) -> str:
        buf, n = redact(self._held, self.literals)
        self.redactions += n
        self._held = ""
        return self._emit(buf)

    def _emit(self, out: str) -> str:
        if self.max_chars and self._sent + len(out) > self.max_chars:
            out = out[: max(0, self.max_chars - self._sent)]
            self.truncated = True
        self._sent += len(out)
        return out
