from __future__ import annotations

import re
from typing import Callable, List, Optional, Tuple

ANAPHORA = re.compile(
    r"\b(it|its|they|them|their|that|this|those|these|he|she|his|her|one|ones|same|there|then|"
    r"also|too|instead|other|another|former|latter)\b|^(and|but|what about|how about|why|so)\b",
    re.I,
)


def needs_rewrite(query: str, has_history: bool) -> bool:
    """Only spend a model call when the question can't stand alone: there is history AND the
    question is short or refers back (pronouns, 'and ...', 'what about ...')."""
    if not has_history:
        return False
    q = query.strip()
    return len(q.split()) <= 6 or bool(ANAPHORA.search(q))


PROMPT = """Rewrite the user's last question as ONE standalone question that can be understood \
without the conversation. Keep every name, number, error code and technical term from the earlier \
turns that the question depends on. Do not answer it. Output only the question.

Example 1
Previous question: What is the SLA for Tier 2 support?
Last question: And for Tier 3?
Standalone question: What is the SLA for Tier 3 support?

Example 2
Previous question: How much is the remote office stipend?
Last question: Who approves it?
Standalone question: Who approves the remote office stipend?

Conversation summary: {summary}
Recent turns:
{turns}

Last question: {query}
Standalone question:"""


def concat_followup(query: str, recent: List[Tuple[str, str]]) -> Tuple[str, bool]:
    """No-model rewrite: prepend the previous user question. Zero latency, cannot drift."""
    if not recent:
        return query, False
    return f"{recent[-1][0].strip()} {query.strip()}", True


def _sane(original: str, rewritten: str) -> bool:
    if not rewritten or "\n" in rewritten:
        return False
    if len(rewritten) > max(240, 4 * len(original)):
        return False
    return rewritten.endswith("?") or len(rewritten.split()) >= 3


def rewrite_followup(
    complete: Callable[[str], str],
    query: str,
    summary: str,
    recent: List[Tuple[str, str]],
) -> Tuple[str, bool]:
    """Returns (standalone_query, was_rewritten). Never raises: any failure returns the original."""
    try:
        turns = "\n".join(f"User: {q}\nAssistant: {a[:300]}" for q, a in recent[-2:]) or "(none)"
        out = complete(PROMPT.format(summary=summary or "(none)", turns=turns, query=query)).strip()
        out = out.splitlines()[0].strip().strip('"') if out else ""
        if out.lower().startswith("standalone question:"):
            out = out.split(":", 1)[1].strip()
        if _sane(query, out):
            return out, out != query
    except Exception:  # noqa: BLE001 - memory is optional, the answer must still go out
        pass
    return query, False
