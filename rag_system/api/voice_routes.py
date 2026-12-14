"""Voice endpoints: POST /api/voice/ticket (authenticated) and the /ws/voice WebSocket (ticket in the query string)."""
from __future__ import annotations

import json
import threading
from http import HTTPStatus
from typing import Callable
from urllib.parse import urlparse

from flask import Flask, g, jsonify, request
from loguru import logger

from rag_system import metrics
from rag_system.voice.providers import SpeechRegistry
from rag_system.voice.session import VoiceSession
from rag_system.voice.ticket import TicketError, VoiceTickets


class VoiceHub:
    """Counts live calls: a global cap and one call per user, so voice cannot starve the rest of the service."""

    def __init__(self, max_calls: int):
        self.max_calls, self._active, self._users, self._lock = max_calls, 0, set(), threading.Lock()

    def acquire(self, user_id) -> str | None:
        with self._lock:
            if self._active >= self.max_calls:
                return "busy"
            if user_id and user_id in self._users:
                return "already_in_call"
            self._active += 1
            if user_id:
                self._users.add(user_id)
        return None

    def release(self, user_id) -> None:
        with self._lock:
            self._active = max(0, self._active - 1)
            self._users.discard(user_id)


def register_voice(app: Flask, settings, chat_service, limits, error: Callable, client_ip: Callable[[], str],
                   redis_client=None, registry: SpeechRegistry | None = None, vad_factory=None, tracer=None) -> None:
    from flask_sock import Sock
    from simple_websocket import ConnectionClosed

    registry = registry or SpeechRegistry(settings.voice_config, settings.voice_models_dir)
    tickets = VoiceTickets(settings.jwt_secret or settings.secret_key, settings.voice_ticket_ttl_seconds, redis_client)
    hub = VoiceHub(settings.voice_max_concurrent_calls)
    sock = Sock(app)
    app.extensions["voice"] = {"registry": registry, "tickets": tickets, "hub": hub}
    if vad_factory is None:
        from rag_system.voice.vad import SileroVAD

        vad_factory = lambda: SileroVAD().prob  # noqa: E731
    threading.Thread(target=registry.preload, daemon=True, name="voice-preload").start()

    @app.post("/api/voice/ticket")
    def voice_ticket():
        user = g.user.id if getattr(g, "user", None) else None
        d = limits.window(f"voice:ticket:{user or client_ip()}", 10, 60) if limits else None
        if d is not None and not d.allowed:
            return error("Too many voice calls started, slow down", HTTPStatus.TOO_MANY_REQUESTS)
        return jsonify({"ticket": tickets.issue(user), "expires_in": settings.voice_ticket_ttl_seconds,
                        "path": "/ws/voice", "stt_providers": list(registry.stt), "default_stt": registry.stt_default})

    def _origin_ok() -> bool:
        origin = request.headers.get("Origin")
        if not origin:
            return True  # not a browser (scripts, tests); the ticket still gates access
        return origin in settings.cors_origins or urlparse(origin).netloc == request.host

    @sock.route("/ws/voice")
    def voice_ws(ws):
        def deny(code: str):
            try:
                ws.send(json.dumps({"type": "error", "code": code}))
            finally:
                ws.close()

        if not _origin_ok():
            metrics.GUARDRAIL_BLOCKS.labels(kind="voice_origin").inc()
            return deny("origin_not_allowed")
        try:
            user_id = tickets.redeem(request.args.get("ticket", ""))
        except TicketError:
            metrics.GUARDRAIL_BLOCKS.labels(kind="voice_ticket").inc()
            return deny("bad_ticket")
        busy = hub.acquire(user_id)
        if busy:
            return deny(busy)
        session = None
        try:
            session = VoiceSession(
                chat=chat_service, registry=registry, settings=settings, limits=limits,
                tracer=tracer or chat_service.tracer, user_id=user_id, ip=client_ip(),
                send_json=lambda m: ws.send(json.dumps(m)), send_audio=lambda b: ws.send(b), prob_fn=vad_factory(),
            )
            session.start()
            while not session.closed:
                try:
                    msg = ws.receive(timeout=1.0)
                except ConnectionClosed:
                    break
                if msg is None:
                    if session.clock() - session.started_at > settings.voice_max_call_seconds:
                        session._json({"type": "error", "code": "call_too_long"})
                        break
                    continue
                if isinstance(msg, (bytes, bytearray)):
                    session.on_audio(bytes(msg))
                else:
                    try:
                        session.on_control(json.loads(msg))
                    except (ValueError, TypeError):
                        session._json({"type": "error", "code": "bad_message"})
        except Exception:  # noqa: BLE001
            logger.exception("voice websocket crashed")
        finally:
            if session is not None:
                session.close()
                session.join(3)
            hub.release(user_id)
