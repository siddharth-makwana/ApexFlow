"""Per-request stage timings and ordered stage events. No-op unless a Timings object is active in this context.

`stages` aggregates by name (what the API returns and Prometheus observes); `events` keeps every occurrence with its wall-clock
start/end and a few small attributes, which is what the Opik trace is built from."""
from __future__ import annotations

import contextvars
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional


@dataclass
class Event:
    name: str
    start: float  # time.time()
    end: float
    attrs: Dict[str, Any] = field(default_factory=dict)

    @property
    def ms(self) -> float:
        return (self.end - self.start) * 1000


class Handle:
    """Lets a stage attach small facts (counts, model id, scores) while it runs."""

    def __init__(self) -> None:
        self.attrs: Dict[str, Any] = {}

    def set(self, **attrs: Any) -> None:
        self.attrs.update(attrs)


class Timings:
    def __init__(self) -> None:
        self.stages: Dict[str, float] = {}  # name -> total ms
        self.counts: Dict[str, int] = {}
        self.events: List[Event] = []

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
def stage(name: str) -> Iterator[Handle]:
    h = Handle()
    t = _current.get()
    if t is None:
        yield h
        return
    wall0, t0 = time.time(), time.perf_counter()
    try:
        yield h
    finally:
        ms = (time.perf_counter() - t0) * 1000
        t.add(name, ms)
        t.events.append(Event(name, wall0, wall0 + ms / 1000, h.attrs))
