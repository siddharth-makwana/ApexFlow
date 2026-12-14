from __future__ import annotations

from typing import List, Tuple

Turn = Tuple[str, str]  # (user question, assistant answer)


def estimate_tokens(text: str) -> int:
    """Cheap estimate (~4 chars/token). Same rule as ModelProvider.count_tokens."""
    return len(text) // 4 + 1


def turn_tokens(turn: Turn) -> int:
    return estimate_tokens(turn[0]) + estimate_tokens(turn[1]) + 4


def fit_recent_turns(turns: List[Turn], budget: int) -> List[Turn]:
    """Newest turns that fit in `budget` tokens, returned oldest-first. Always keeps at least
    the newest turn if it alone fits; an over-long single turn is dropped rather than truncated."""
    kept: List[Turn] = []
    used = 0
    for turn in reversed(turns):
        cost = turn_tokens(turn)
        if used + cost > budget:
            break
        kept.append(turn)
        used += cost
    return list(reversed(kept))
