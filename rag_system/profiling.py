"""Per-request stage timings. No-op unless a Timings object is active in this context."""
from __future__ import annotations

import contextvars
import time
from contextlib import contextmanager
from typing import Dict, Iterator, List, Optional


class Timings:
    def __init__(self) -> None:
        self.stages: Dict[str, float] = {}  # name -> total ms
        self.counts: Dict[str, int] = {}

    def add(self, name: str, ms: float) -> None:
        self.stages[name] = self.stages.get(name, 0.0) + ms
        self.counts[name] = self.counts.get(name, 0) + 1

    def as_dict(self) -> Dict[str, Dict[str, float]]:
        return {k: {"ms": round(v, 1), "calls": self.counts[k]} for k, v in self.stages.items()}


_current: contextvars.ContextVar[Optional[Timings]] = contextvars.ContextVar("timings", default=None)


def start() -> Timings:
    t = Timings()
    _current.set(t)
    return t


def current() -> Optional[Timings]:
    return _current.get()


@contextmanager
def stage(name: str) -> Iterator[None]:
    t = _current.get()
    if t is None:
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        t.add(name, (time.perf_counter() - t0) * 1000)
