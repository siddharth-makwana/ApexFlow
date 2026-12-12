from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

from loguru import logger

from rag_system.memory.budget import Turn, fit_recent_turns, turn_tokens
from rag_system.memory.facts import EXTRACT_PROMPT, FactStore, parse_facts, worth_extracting

SUMMARY_PROMPT = """Update the running summary of a conversation. Keep names, numbers, decisions and \
what the user asked about. At most 120 words. Output only the new summary.

Previous summary: {summary}

New turns to fold in:
{turns}

New summary:"""


@dataclass
class MemoryContext:
    summary: str = ""
    recent: List[Turn] = field(default_factory=list)
    facts: List[str] = field(default_factory=list)
    total_turns: int = 0

    @property
    def has_history(self) -> bool:
        return self.total_turns > 0


@dataclass
class _State:
    turns: List[Turn] = field(default_factory=list)
    summary: str = ""
    folded: int = 0  # turns[:folded] are represented by `summary`
    lock: threading.Lock = field(default_factory=threading.Lock)


class MemoryService:
    """Per-session short-term memory (+ rolling summary) and per-user long-term facts.

    Everything is fail-open: an exception inside memory is logged and the answer goes out
    without it. Stored text is only ever shown to the model as labelled data.

    Deviation from the plan: summaries live in process memory (LRU), not MongoDB. The Flask
    service has no Mongo client and the `rag-mongodb` container belongs to the Express API.
    """

    def __init__(
        self,
        mode: str = "rolling",  # rolling | full | off
        history_token_budget: int = 500,
        max_sessions: int = 500,
        complete: Optional[Callable[[str], str]] = None,  # small local model, temperature 0
        facts: Optional[FactStore] = None,
        background: bool = True,
    ):
        self.mode = mode
        self.budget = history_token_budget
        self._max_sessions = max_sessions
        self._complete = complete
        self._facts = facts
        self._background = background
        self._states: "OrderedDict[str, _State]" = OrderedDict()
        self._lock = threading.Lock()

    # -- state -------------------------------------------------------------
    def _state(self, session_id: str, create: bool) -> Optional[_State]:
        with self._lock:
            st = self._states.get(session_id)
            if st is None and create:
                st = self._states[session_id] = _State()
                while len(self._states) > self._max_sessions:
                    self._states.popitem(last=False)
            elif st is not None:
                self._states.move_to_end(session_id)
            return st

    def has_history(self, session_id: Optional[str]) -> bool:
        if not session_id or self.mode == "off":
            return False
        with self._lock:
            st = self._states.get(session_id)
        return bool(st and st.turns)

    def forget(self, session_id: str) -> None:
        with self._lock:
            self._states.pop(session_id, None)

    # -- read path (on the critical path: keep it cheap) ---------------------
    def context(self, session_id: Optional[str], user_id: Optional[str], query: str) -> MemoryContext:
        if self.mode == "off" or not session_id:
            return MemoryContext()
        try:
            ctx = MemoryContext()
            st = self._state(session_id, create=False)
            if st is not None:
                with st.lock:
                    pending = st.turns[st.folded:]
                    ctx.total_turns = len(st.turns)
                    if self.mode == "full":
                        ctx.recent = list(st.turns)
                    else:
                        ctx.summary = st.summary
                        ctx.recent = fit_recent_turns(pending, self.budget)
            uid = user_id or None
            if self._facts is not None and uid:
                ctx.facts = self._facts.top(uid, query)
            return ctx
        except Exception:  # noqa: BLE001
            logger.exception("memory.context failed; continuing without memory")
            return MemoryContext()

    # -- write path ----------------------------------------------------------
    def record_turn(self, session_id: Optional[str], question: str, answer: str) -> None:
        if self.mode == "off" or not session_id:
            return
        try:
            st = self._state(session_id, create=True)
            with st.lock:
                st.turns.append((question, answer))
        except Exception:  # noqa: BLE001
            logger.exception("memory.record_turn failed")

    def after_turn(self, session_id: Optional[str], user_id: Optional[str], question: str) -> None:
        """Summarising and fact extraction: run after `done` so they never add to TTFT."""
        if self.mode == "off" or not session_id:
            return
        if self._background:
            threading.Thread(target=self._after_turn, args=(session_id, user_id, question), daemon=True).start()
        else:
            self._after_turn(session_id, user_id, question)

    def _after_turn(self, session_id: str, user_id: Optional[str], question: str) -> None:
        try:
            if self.mode == "rolling":
                self._fold_if_needed(session_id)
        except Exception:  # noqa: BLE001
            logger.exception("memory summary failed")
        try:
            uid = user_id or None
            if self._facts is not None and uid and self._complete and worth_extracting(question):
                facts = parse_facts(self._complete(EXTRACT_PROMPT.format(message=question)))
                if facts:
                    self._facts.add(uid, facts)
        except Exception:  # noqa: BLE001
            logger.exception("memory fact extraction failed")

    def _fold_if_needed(self, session_id: str) -> None:
        st = self._state(session_id, create=False)
        if st is None or self._complete is None:
            return
        with st.lock:
            pending = st.turns[st.folded:]
            used = sum(turn_tokens(t) for t in pending)
            if used <= self.budget:
                return
            take, freed = 0, 0
            while take < len(pending) - 1 and used - freed > self.budget // 2:  # keep newest turn raw
                freed += turn_tokens(pending[take])
                take += 1
            if take == 0:
                return
            to_fold, old_summary = pending[:take], st.summary
        text = "\n".join(f"User: {q}\nAssistant: {a[:400]}" for q, a in to_fold)
        new_summary = self._complete(SUMMARY_PROMPT.format(summary=old_summary or "(none)", turns=text)).strip()
        if new_summary:
            with st.lock:
                st.summary, st.folded = new_summary[:1200], st.folded + take
