"""Opik tracing: one trace per answered question (and per voice turn), with a child span per pipeline stage.

Design rules
- Off by default (`OPIK_ENABLED`); when off, building a trace costs a few dict operations and nothing is sent.
- Fail open and never block: traces go through a bounded queue to a daemon thread that owns the Opik client (created lazily in
  that thread, so an unreachable Opik cannot slow a request). A full queue drops the trace and counts it.
- Built from the stage events the request already records (`profiling`), with explicit timestamps, so streaming generators and
  worker threads need no decorator context.
- Privacy: strings pass through the same redaction as answers (key shapes, JWTs, configured secrets, canaries) and are truncated;
  audio bytes, cookies and tokens are never attached (voice traces carry transcripts only).
"""
from __future__ import annotations

import contextvars
import os
import queue
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional

from loguru import logger

MAX_STR = 2000


def new_id() -> str:
    """UUIDv7 (Opik requires time-ordered ids)."""
    ms = int(time.time() * 1000)
    rand = uuid.uuid4().int
    value = (ms & ((1 << 48) - 1)) << 80 | 0x7 << 76 | ((rand >> 64) & 0xFFF) << 64 | 0b10 << 62 | (rand & ((1 << 62) - 1))
    return str(uuid.UUID(int=value))


def _dt(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, tz=timezone.utc)


class TraceBuilder:
    """Collects spans, then `finish()` hands the trace to the sender. Parent links are by span id."""

    def __init__(self, tracer: "Tracer", name: str, *, input: Dict[str, Any] | None = None,
                 metadata: Dict[str, Any] | None = None, tags: Iterable[str] = (), start: float | None = None,
                 thread_id: str | None = None):
        self.tracer = tracer
        self.id = new_id()
        self.name = name
        self.input = input or {}
        self.metadata = metadata or {}
        self.tags = list(tags)
        self.start = start if start is not None else time.time()
        self.thread_id = thread_id
        self.spans: List[Dict[str, Any]] = []
        self.finished = False

    def span(self, name: str, start: float, end: float, *, type: str = "general", input: Dict[str, Any] | None = None,
             output: Dict[str, Any] | None = None, metadata: Dict[str, Any] | None = None,
             parent: str | None = None, usage: Dict[str, int] | None = None, model: str | None = None,
             provider: str | None = None, span_id: str | None = None) -> str:
        sid = span_id or new_id()
        self.spans.append({"id": sid, "name": name, "start": start, "end": max(end, start), "type": type, "input": input,
                           "output": output, "metadata": metadata, "parent": parent, "usage": usage, "model": model,
                           "provider": provider})
        return sid

    def add_stage_events(self, events: Iterable[Any], parent: str | None = None) -> None:
        """Turn `profiling` events into spans (llm_call becomes an llm span with model and usage)."""
        for e in events:
            a = dict(e.attrs)
            if e.name == "llm_call":
                usage = None
                if a.get("input_tokens") is not None:
                    usage = {"prompt_tokens": int(a.get("input_tokens") or 0), "completion_tokens": int(a.get("output_tokens") or 0)}
                model = a.get("model")
                meta = {k: a[k] for k in ("requested", "fallbacks", "cost", "ttft_ms") if k in a}
                self.span("llm_call", e.start, e.end, type="llm", metadata=meta or None, usage=usage, model=model,
                          provider=a.get("provider"), parent=parent)
            else:
                query = a.pop("query", None) or a.pop("rewritten_query", None)
                self.span(e.name, e.start, e.end, type="tool" if e.name == "tool_calls" else "general",
                          input={"query": query} if query else None, output=a or None, parent=parent)

    def finish(self, output: Dict[str, Any] | None = None, *, end: float | None = None, error: str | None = None,
               metadata: Dict[str, Any] | None = None) -> None:
        if self.finished:
            return
        self.finished = True
        if metadata:
            self.metadata.update(metadata)
        self.tracer.submit({"id": self.id, "name": self.name, "input": self.input, "output": output or {},
                            "metadata": self.metadata, "tags": self.tags, "start": self.start,
                            "end": end if end is not None else time.time(), "error": error, "spans": self.spans,
                            "thread_id": self.thread_id})


class Tracer:
    def __init__(self, *, enabled: bool = False, host: str = "", project: str = "apexflow-live", workspace: str | None = None,
                 queue_size: int = 200, client_factory: Callable[[], Any] | None = None,
                 sanitize: Callable[[str], str] | None = None):
        self.enabled = enabled
        self.host, self.project, self.workspace = host, project, workspace
        self.sanitize = sanitize or (lambda s: s)
        self._client_factory = client_factory
        self._client: Any = None
        self._q: "queue.Queue[Optional[dict]]" = queue.Queue(maxsize=queue_size)
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.sent = self.dropped = self.failed = 0
        self._failures_logged = 0

    # -- building -------------------------------------------------------
    def builder(self, name: str, **kw: Any) -> TraceBuilder:
        return TraceBuilder(self, name, **kw)

    # -- sending --------------------------------------------------------
    def submit(self, record: dict) -> None:
        if not self.enabled:
            return
        try:
            self._ensure_thread()
            self._q.put_nowait(self._clean(record))
        except queue.Full:
            self.dropped += 1
        except Exception:  # noqa: BLE001 - tracing must never break a request
            self.failed += 1

    def flush(self, timeout: float = 15.0) -> bool:
        """Wait until queued traces are sent, then flush the SDK's own batching. For tests and scripts."""
        if not self.enabled:
            return True
        deadline = time.time() + timeout
        while time.time() < deadline and (self._q.unfinished_tasks > 0):
            time.sleep(0.05)
        done = self._q.unfinished_tasks == 0
        try:
            if self._client is not None and hasattr(self._client, "flush"):
                self._client.flush(timeout=max(1, int(deadline - time.time())))
        except Exception:  # noqa: BLE001
            pass
        return done

    def _ensure_thread(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._run, name="opik-sender", daemon=True)
            self._thread.start()

    def _get_client(self) -> Any:
        if self._client is None:
            if self._client_factory is not None:
                self._client = self._client_factory()
            else:
                import opik  # imported lazily: optional dependency

                self._client = opik.Opik(project_name=self.project, workspace=self.workspace, host=self.host or None,
                                         _show_misconfiguration_message=False)
        return self._client

    def _run(self) -> None:
        while True:
            rec = self._q.get()
            try:
                if rec is None:
                    return
                self._send(rec)
                self.sent += 1
            except Exception as exc:  # noqa: BLE001
                self.failed += 1
                self._client = None if self._client_factory is None else self._client  # retry with a fresh client later
                if self._failures_logged < 3:
                    self._failures_logged += 1
                    logger.warning("Opik trace not sent ({}): {}", type(exc).__name__, str(exc)[:200])
            finally:
                self._q.task_done()

    def _send(self, r: dict) -> None:
        c = self._get_client()
        err = {"exception_type": "Error", "message": r["error"][:300], "traceback": ""} if r["error"] else None
        kw: Dict[str, Any] = {}
        if r.get("thread_id"):
            kw["thread_id"] = r["thread_id"]
        c.trace(id=r["id"], name=r["name"], start_time=_dt(r["start"]), end_time=_dt(r["end"]), input=r["input"],
                output=r["output"], metadata=r["metadata"], tags=r["tags"], project_name=self.project, error_info=err, **kw)
        for s in r["spans"]:
            extra: Dict[str, Any] = {}
            if s["usage"]:
                extra["usage"] = s["usage"]
            if s["model"]:
                extra["model"] = s["model"]
            if s["provider"]:
                extra["provider"] = s["provider"]
            c.span(trace_id=r["id"], id=s["id"], parent_span_id=s["parent"], name=s["name"], type=s["type"],
                   start_time=_dt(s["start"]), end_time=_dt(s["end"]), input=s["input"], output=s["output"],
                   metadata=s["metadata"], project_name=self.project, **extra)

    # -- privacy --------------------------------------------------------
    def _clean(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return self.sanitize(obj)[:MAX_STR]
        if isinstance(obj, dict):
            return {k: self._clean(v) for k, v in obj.items() if k not in ("audio", "pcm", "cookie", "token", "authorization")}
        if isinstance(obj, (list, tuple)):
            return [self._clean(v) for v in list(obj)[:50]]
        if isinstance(obj, (bytes, bytearray)):
            return f"<{len(obj)} bytes omitted>"
        return obj

    def stats(self) -> Dict[str, int]:
        return {"sent": self.sent, "dropped": self.dropped, "failed": self.failed, "queued": self._q.qsize()}


_NOOP = Tracer(enabled=False)
# A voice turn installs its own builder here so the chat pipeline's spans nest under it instead of making a second trace.
external: contextvars.ContextVar[Optional[tuple]] = contextvars.ContextVar("apexflow_external_trace", default=None)


def from_settings(settings: Any, sanitize: Callable[[str], str] | None = None) -> Tracer:
    if not getattr(settings, "opik_enabled", False):
        return Tracer(enabled=False)
    return Tracer(enabled=True, host=settings.opik_url, project=settings.opik_project, workspace=settings.opik_workspace or None,
                  queue_size=settings.opik_queue_size, sanitize=sanitize)
