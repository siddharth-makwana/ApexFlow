from __future__ import annotations

import time
import uuid
from http import HTTPStatus
from typing import Any, Dict, Tuple

import json

from pathlib import Path

from flask import Flask, Response, g, jsonify, request, send_from_directory
from flask_cors import CORS
from flask_socketio import SocketIO, emit, join_room, leave_room
from loguru import logger
from pydantic import ValidationError
from werkzeug.exceptions import HTTPException

from rag_system.api.auth_routes import (ACCESS_COOKIE, build_auth_blueprint, origin_allowed, resolve_identity)
from rag_system.api.net import client_ip
from rag_system import metrics
from rag_system.auth import AuthService, AuthStore, Identity
from rag_system.db import connect
from rag_system.api.schemas import ChatRequest, OpenAIChatCompletionRequest
from rag_system.config import AppSettings, get_settings
from rag_system.logging import configure_logging
from rag_system.services.chat_service import ChatService
from rag_system.limits import LimitService, QuotaExceeded, Verdict


def create_app(settings: AppSettings | None = None, chat_service: ChatService | None = None,
               redis_client=None, password_hasher=None, voice_registry=None, voice_vad=None, mongo_db=None) -> Tuple[Flask, SocketIO]:
    settings = settings or get_settings()
    settings.ensure_directories()
    configure_logging(settings)

    app = Flask(__name__)
    app.config["SECRET_KEY"] = settings.secret_key
    app.config["MAX_CONTENT_LENGTH"] = settings.max_content_length_bytes
    app.config["UPLOAD_FOLDER"] = settings.upload_folder

    CORS(
        app,
        supports_credentials=True,  # the httpOnly auth cookies must reach the API from the dev frontend origin
        resources={
            r"/*": {
                "origins": settings.cors_origins,
                "methods": ["GET", "POST", "PUT", "DELETE", "OPTIONS"],
                "allow_headers": ["Content-Type", "Authorization", "X-Request-ID"],
            }
        },
    )

    socketio = SocketIO(
        app, cors_allowed_origins=settings.cors_origins, async_mode="threading"
    )
    db = mongo_db if mongo_db is not None else connect(settings)  # None when MONGO_URI is not set
    chat_service = chat_service or ChatService(settings, db=db)
    auth_service: AuthService | None = None
    if settings.auth_required:
        if db is None:
            raise RuntimeError("AUTH_REQUIRED needs MongoDB for accounts: set MONGO_URI in .env (MONGO_URI=memory:// for an offline smoke test)")
        auth_service = AuthService(
            AuthStore(db), settings.jwt_secret,
            access_ttl=settings.access_token_ttl_seconds, refresh_ttl=settings.refresh_token_ttl_seconds,
            hasher=password_hasher,
        )
    app.extensions["auth_service"] = auth_service
    if auth_service is not None and settings.seed_users:
        logger.info("Seeded accounts: {}", ", ".join(auth_service.seed(settings.seed_users)))

    app.extensions["chat_service"] = chat_service
    app.extensions["socketio"] = socketio
    if redis_client is None and settings.redis_url:
        import redis

        redis_client = redis.Redis.from_url(settings.redis_url, decode_responses=True,
                                            socket_timeout=settings.redis_timeout_seconds,
                                            socket_connect_timeout=settings.redis_timeout_seconds)
    limits = LimitService(settings, redis_client)
    chat_service.limits = limits
    if redis_client is not None:
        chat_service.attach_redis(redis_client)  # answer + embedding caches shared across workers
    app.extensions["limits"] = limits

    def _get_request_id() -> str:
        return getattr(g, "request_id", str(uuid.uuid4()))

    def _error(message: str, status: HTTPStatus):
        payload = {
            "error": message,
            "request_id": _get_request_id(),
        }
        return jsonify(payload), status

    if auth_service is not None:
        app.register_blueprint(build_auth_blueprint(settings, auth_service, _error, limits))

    if settings.voice_enabled:
        from rag_system.api.voice_routes import register_voice

        register_voice(app, settings, chat_service, limits, _error,
                       client_ip=lambda: client_ip(request, settings.trusted_proxy_hops), redis_client=redis_client,
                       registry=voice_registry, vad_factory=voice_vad)

    def _require_admin():
        """403 unless the caller is an admin. With auth off (local dev) nothing is enforced."""
        if auth_service is not None and not (g.user and g.user.is_admin):
            return _error("Admin only", HTTPStatus.FORBIDDEN)
        return None

    def _caller_id(client_supplied: str | None) -> str | None:
        """The user id used for memory, facts and session ownership. With auth on it comes ONLY from the
        verified token; a user_id in the request body is ignored. With auth off (dev, eval scripts) the
        client-supplied value is kept, as before."""
        if auth_service is not None:
            return g.user.id if g.user else None
        return client_supplied

    def _limited(verdict: Verdict):
        response, status = _error(verdict.message or "Rate limit exceeded", HTTPStatus.TOO_MANY_REQUESTS)
        body = response.get_json()
        body.update({"limit": verdict.scope, "retry_after": verdict.retry_after})
        response = jsonify(body)
        response.headers["Retry-After"] = str(max(1, verdict.retry_after))
        return response, status

    def _chat_rate(model: str | None, private: bool, user_id: str | None):
        """Per-user / per-IP window for a chat request, stricter for cloud models. Returns a 429 or None."""
        cloud = chat_service.is_cloud(model, private)
        verdict = limits.check_rate(user_id, client_ip(request, settings.trusted_proxy_hops), cloud)
        return None if verdict.allowed else _limited(verdict)

    @app.before_request
    def _before_request() -> None:
        g.request_start = time.perf_counter()
        request_id = request.headers.get("X-Request-ID")
        g.request_id = request_id or str(uuid.uuid4())
        g.user = None

        if not request.path.startswith("/api/upload"):
            limit = settings.max_json_body_bytes  # uploads keep their own, larger cap
            request.max_content_length = limit  # also covers chunked bodies with no Content-Length
            if request.content_length is not None and request.content_length > limit:
                metrics.GUARDRAIL_BLOCKS.labels(kind="body_too_large").inc()
                return _error("Request body too large", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)

        public_paths = {"/livez", "/readyz", "/health", "/openapi.json", "/metrics"}
        if request.path in public_paths:
            return

        if auth_service is not None:
            if not origin_allowed(settings):
                return _error("Origin not allowed", HTTPStatus.FORBIDDEN)
            g.user = resolve_identity(
                auth_service, request.headers.get("Authorization", ""), request.cookies.get(ACCESS_COOKIE)
            )
            if request.path in {"/auth/login", "/auth/refresh", "/auth/logout", "/auth/register"}:
                pass  # these authenticate themselves
            elif g.user is None and (request.path.startswith("/api/") or request.path.startswith("/auth/")):
                return _error("Unauthorized", HTTPStatus.UNAUTHORIZED)
        elif request.path.startswith("/auth/"):
            return

        if settings.enable_gateway_auth and settings.api_gateway_token:
            token = request.headers.get("Authorization", "")
            expected = f"Bearer {settings.api_gateway_token}"
            if token != expected:
                return _error("Unauthorized", HTTPStatus.UNAUTHORIZED)

        if settings.enable_rate_limit and request.path.startswith("/api/"):
            client_key = client_ip(request, settings.trusted_proxy_hops)
            verdict = limits.check_api(client_key)
            if not verdict.allowed:
                return _limited(verdict)

    @app.after_request
    def _after_request(response):
        response.headers["X-Request-ID"] = _get_request_id()
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        # frame-ancestors instead of X-Frame-Options so a Hugging Face Space can still embed its own page
        response.headers.setdefault("Content-Security-Policy", "frame-ancestors 'self' https://huggingface.co")
        elapsed_ms = round((time.perf_counter() - g.request_start) * 1000, 2)
        route = request.url_rule.rule if request.url_rule else "unmatched"  # rule, not path: bounded cardinality
        metrics.REQUESTS.labels(route=route, method=request.method, status=str(response.status_code)).inc()
        metrics.REQUEST_SECONDS.labels(route=route).observe(elapsed_ms / 1000)
        logger.info(
            "{method} {path} -> {status} ({elapsed} ms) [request_id={request_id}]",
            method=request.method,
            path=request.path,
            status=response.status_code,
            elapsed=elapsed_ms,
            request_id=_get_request_id(),
        )
        return response

    def _metrics_allowed() -> bool:
        if auth_service is None and not settings.metrics_token:
            return True
        header = request.headers.get("Authorization", "")
        if settings.metrics_token and header == f"Bearer {settings.metrics_token}":
            return True
        user = resolve_identity(auth_service, header, request.cookies.get(ACCESS_COOKIE)) if auth_service else None
        return bool(user and user.is_admin)

    @app.get("/metrics")
    def prometheus_metrics():
        if not _metrics_allowed():
            return _error("Unauthorized", HTTPStatus.UNAUTHORIZED)
        from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

        return Response(generate_latest(metrics.REGISTRY), mimetype=CONTENT_TYPE_LATEST)

    @app.get("/api/admin/client-ip")
    def admin_client_ip():
        """Check TRUSTED_PROXY_HOPS after deploying: `computed` must be YOUR address, not a proxy's."""
        denied = _require_admin()
        if denied:
            return denied
        return jsonify({"computed": client_ip(request, settings.trusted_proxy_hops),
                        "trusted_proxy_hops": settings.trusted_proxy_hops, "remote_addr": request.remote_addr,
                        "x_forwarded_for": request.headers.get("X-Forwarded-For", "")})

    @app.get("/api/admin/stats")
    def admin_stats():
        denied = _require_admin()
        if denied:
            return denied
        return jsonify({"success": True, "stats": metrics.snapshot(), "request_id": _get_request_id()})

    # resolve now: send_from_directory() treats a relative path as relative to this package, not the working directory
    static_dir = Path(settings.static_dir).resolve() if settings.static_dir else None
    if static_dir is not None and (static_dir / "index.html").exists():
        @app.get("/", defaults={"path": ""})
        @app.get("/<path:path>")
        def frontend(path: str):
            """The built React app, served from this process (one container). API-looking paths that matched no
            route stay 404 instead of returning the page."""
            if path.startswith(("api/", "auth/", "socket.io/")):
                return _error("Not found", HTTPStatus.NOT_FOUND)
            target = (static_dir / path).resolve()
            if path and target.is_file() and static_dir.resolve() in target.parents:
                resp = send_from_directory(static_dir, path)
                if path.startswith("assets/"):
                    resp.headers["Cache-Control"] = "public, max-age=604800, immutable"
                return resp
            resp = send_from_directory(static_dir, "index.html")
            resp.headers["Cache-Control"] = "no-cache"
            return resp

    @app.get("/livez")
    def liveness():
        return (
            jsonify({"status": "alive", "request_id": _get_request_id()}),
            HTTPStatus.OK,
        )

    @app.get("/readyz")
    def readiness():
        ready = chat_service.is_ready()
        status = HTTPStatus.OK if ready else HTTPStatus.SERVICE_UNAVAILABLE
        return (
            jsonify(
                {
                    "status": "ready" if ready else "not_ready",
                    "request_id": _get_request_id(),
                }
            ),
            status,
        )

    @app.get("/health")
    def health_check():
        return (
            jsonify({**chat_service.health(), "request_id": _get_request_id()}),
            HTTPStatus.OK,
        )

    @app.get("/api/system/info")
    def system_info():
        return (
            jsonify(
                {
                    "success": True,
                    **chat_service.system_info(),
                    "request_id": _get_request_id(),
                }
            ),
            HTTPStatus.OK,
        )

    @app.get("/api/tools")
    def tools():
        info = chat_service.system_info()
        return (
            jsonify(
                {
                    "success": True,
                    "tools": info.get("backend_tools", []),
                    "request_id": _get_request_id(),
                }
            ),
            HTTPStatus.OK,
        )

    @app.get("/openapi.json")
    def openapi_spec():
        spec: Dict[str, Any] = {
            "openapi": "3.0.3",
            "info": {
                "title": settings.app_name,
                "version": settings.api_version,
                "description": "Production RAG chatbot API",
            },
            "paths": {
                "/api/chat": {
                    "post": {
                        "summary": "Chat with the RAG assistant",
                        "requestBody": {"required": True},
                    }
                },
                "/api/chat/stream": {
                    "post": {"summary": "Streaming chat (SSE: tool_call, sources, token, done, error)"}
                },
                "/api/chat/completions": {
                    "post": {
                        "summary": "OpenAI-compatible chat completions endpoint",
                        "requestBody": {"required": True},
                    }
                },
                "/api/session": {"post": {"summary": "Create a session"}},
                "/api/upload": {"post": {"summary": "Upload and index a document"}},
                "/api/strategies": {"get": {"summary": "List retrieval strategies"}},
                "/api/system/info": {
                    "get": {"summary": "Get runtime system information"}
                },
                "/api/tools": {
                    "get": {
                        "summary": "Get available backend tools for agentic chaining"
                    }
                },
            },
        }
        return jsonify(spec), HTTPStatus.OK

    @app.post("/api/chat")
    def chat():
        try:
            payload = ChatRequest.model_validate(request.get_json(silent=True) or {})
            limited = _chat_rate(payload.model, payload.private, _caller_id(payload.user_id))
            if limited:
                return limited
            result = chat_service.process_chat(
                query=payload.query,
                strategy=payload.strategy,
                session_id=payload.session_id,
                model=payload.model,
                private=payload.private,
                user_id=_caller_id(payload.user_id),
                use_cache=payload.use_cache,
            )

            return (
                jsonify(
                    {
                        "success": True,
                        "session_id": result["session_id"],
                        "result": result["result"],
                        "request_id": _get_request_id(),
                    }
                ),
                HTTPStatus.OK,
            )
        except QuotaExceeded as exc:
            return _limited(exc.verdict)
        except PermissionError:
            return _error("Session not found", HTTPStatus.NOT_FOUND)
        except ValidationError as exc:
            return _error(
                exc.errors()[0].get("msg", "Invalid request payload"),
                HTTPStatus.BAD_REQUEST,
            )
        except ValueError as exc:
            return _error(str(exc), HTTPStatus.BAD_REQUEST)
        except HTTPException as exc:  # e.g. 413 raised while reading a chunked body
            return _error(exc.description or exc.name, exc.code or 400)
        except Exception as exc:
            logger.exception("Error in chat endpoint")
            return _error(str(exc), HTTPStatus.INTERNAL_SERVER_ERROR)

    @app.post("/api/chat/stream")
    def chat_stream():
        """Server-sent events with typed events: tool_call, sources, token, done, error."""
        try:
            payload = ChatRequest.model_validate(request.get_json(silent=True) or {})
            limited = _chat_rate(payload.model, payload.private, _caller_id(payload.user_id))
            if limited:
                return limited
            events = chat_service.stream_chat(
                query=payload.query, strategy=payload.strategy, session_id=payload.session_id,
                model=payload.model, private=payload.private, user_id=_caller_id(payload.user_id),
            )
        except QuotaExceeded as exc:
            return _limited(exc.verdict)
        except PermissionError:
            return _error("Session not found", HTTPStatus.NOT_FOUND)
        except ValidationError as exc:
            return _error(exc.errors()[0].get("msg", "Invalid request payload"), HTTPStatus.BAD_REQUEST)
        except ValueError as exc:
            return _error(str(exc), HTTPStatus.BAD_REQUEST)

        def sse():
            try:
                for event, data in events:
                    yield f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"
            finally:
                events.close()  # client gone (Stop / tab closed): free the model

        return Response(
            sse(),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",  # no-transform: proxies must not compress
                "X-Accel-Buffering": "no",  # nginx: do not buffer this response
                "Connection": "keep-alive",
            },
        )

    @app.post("/api/chat/completions")
    def chat_completions():
        try:
            payload = OpenAIChatCompletionRequest.model_validate(
                request.get_json(silent=True) or {}
            )
            limited = _chat_rate(payload.model, False, _caller_id(None))
            if limited:
                return limited
            completion = chat_service.process_openai_completion(
                messages=[item.model_dump(mode="json") for item in payload.messages],
                model=payload.model,
                session_id=payload.session_id,
                strategy=payload.strategy,
                user_id=_caller_id(None),
            )
            return (
                jsonify({**completion, "request_id": _get_request_id()}),
                HTTPStatus.OK,
            )
        except QuotaExceeded as exc:
            return _limited(exc.verdict)
        except PermissionError:
            return _error("Session not found", HTTPStatus.NOT_FOUND)
        except ValidationError as exc:
            return _error(
                exc.errors()[0].get("msg", "Invalid request payload"),
                HTTPStatus.BAD_REQUEST,
            )
        except ValueError as exc:
            return _error(str(exc), HTTPStatus.BAD_REQUEST)
        except HTTPException as exc:
            return _error(exc.description or exc.name, exc.code or 400)
        except Exception as exc:
            logger.exception("Error in chat completions endpoint")
            return _error(str(exc), HTTPStatus.INTERNAL_SERVER_ERROR)

    @app.post("/api/session")
    def create_session():
        session_data = chat_service.create_session(_caller_id(None))
        return (
            jsonify({"success": True, **session_data, "request_id": _get_request_id()}),
            HTTPStatus.OK,
        )

    @app.get("/api/session/<session_id>")
    def get_session(session_id: str):
        session_data = chat_service.get_session(session_id, _caller_id(None))
        if session_data is None:
            return _error("Session not found", HTTPStatus.NOT_FOUND)
        return (
            jsonify(
                {
                    "success": True,
                    "session_id": session_id,
                    "session": session_data,
                    "request_id": _get_request_id(),
                }
            ),
            HTTPStatus.OK,
        )

    @app.delete("/api/session/<session_id>")
    def delete_session(session_id: str):
        if not chat_service.delete_session(session_id, _caller_id(None)):
            return _error("Session not found", HTTPStatus.NOT_FOUND)
        return (
            jsonify({"success": True, "request_id": _get_request_id()}),
            HTTPStatus.OK,
        )

    @app.get("/api/sessions")
    def list_sessions():
        result = chat_service.list_sessions(_caller_id(None))
        return (
            jsonify({"success": True, **result, "request_id": _get_request_id()}),
            HTTPStatus.OK,
        )

    @app.post("/api/upload")
    def upload_document():
        if not (settings.allow_user_uploads and auth_service is not None and g.user):
            denied = _require_admin()  # public demo: only admins manage documents
            if denied:
                return denied
        try:
            if "file" not in request.files:
                return _error("No file provided", HTTPStatus.BAD_REQUEST)

            # Admins publish shared documents (or, with visibility=private, keep one for themselves);
            # a non-admin can only ever upload private to their own id, and only when enabled.
            wants_private = request.form.get("visibility", "public") == "private"
            owner = g.user.id if (g.user and (wants_private or not g.user.is_admin)) else None
            result = chat_service.upload_document(request.files["file"], owner=owner)
            return (
                jsonify({"success": True, **result, "request_id": _get_request_id()}),
                HTTPStatus.OK,
            )
        except ValueError as exc:
            return _error(str(exc), HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            logger.exception("Error uploading document")
            return _error(str(exc), HTTPStatus.INTERNAL_SERVER_ERROR)

    @app.get("/api/models")
    def list_models():
        private = request.args.get("private", "").lower() in {"1", "true", "yes"}
        return (
            jsonify(
                {
                    "success": True,
                    **chat_service.list_models(private=private),
                    "request_id": _get_request_id(),
                }
            ),
            HTTPStatus.OK,
        )

    @app.post("/api/admin/models/reload")
    def reload_models():
        denied = _require_admin()
        if denied:
            return denied
        try:
            return (
                jsonify(
                    {
                        "success": True,
                        **chat_service.reload_models(),
                        "request_id": _get_request_id(),
                    }
                ),
                HTTPStatus.OK,
            )
        except Exception as exc:
            logger.exception("models reload failed")
            return _error(str(exc), HTTPStatus.INTERNAL_SERVER_ERROR)

    @app.get("/api/strategies")
    def get_strategies():
        return (
            jsonify(
                {
                    "success": True,
                    **chat_service.get_strategies(),
                    "request_id": _get_request_id(),
                }
            ),
            HTTPStatus.OK,
        )

    sid_users: Dict[str, Identity | None] = {}

    def _sid_user_id() -> str | None:
        user = sid_users.get(request.sid)
        return user.id if user else None

    @socketio.on("connect")
    def handle_connect(auth=None):
        if auth_service is not None:
            token = (auth or {}).get("token") if isinstance(auth, dict) else None
            header = f"Bearer {token}" if token else request.headers.get("Authorization", "")
            user = resolve_identity(auth_service, header, request.cookies.get(ACCESS_COOKIE))
            if user is None:
                logger.info("Socket connection refused (no valid token)")
                return False  # refuses the handshake
            sid_users[request.sid] = user
        logger.info("Client connected: {}", request.sid)
        emit("connected", {"status": "Connected to RAG server"})

    @socketio.on("disconnect")
    def handle_disconnect():
        sid_users.pop(request.sid, None)
        logger.info("Client disconnected: {}", request.sid)

    @socketio.on("join_session")
    def handle_join_session(data):
        session_id = (data or {}).get("session_id")
        if not session_id:
            emit("error", {"message": "session_id is required"})
            return
        try:
            chat_service.claim_session(session_id, _sid_user_id())
        except PermissionError:
            emit("error", {"message": "Session not found"})
            return
        join_room(session_id)
        emit("joined_session", {"session_id": session_id})

    @socketio.on("leave_session")
    def handle_leave_session(data):
        session_id = (data or {}).get("session_id")
        if not session_id:
            emit("error", {"message": "session_id is required"})
            return
        leave_room(session_id)
        emit("left_session", {"session_id": session_id})

    @socketio.on("chat_message")
    def handle_chat_message(data):
        payload = data or {}
        query = (payload.get("query") or "").strip()
        strategy = payload.get("strategy", "hybrid")
        session_id = payload.get("session_id")
        model = payload.get("model")
        private = bool(payload.get("private", False))

        if not query:
            emit("error", {"message": "Query is required"})
            return

        try:
            cloud = chat_service.is_cloud(model, private)
            verdict = limits.check_rate(_sid_user_id(), client_ip(request, settings.trusted_proxy_hops), cloud)
            if not verdict.allowed:
                emit("error", {"message": verdict.message, "retry_after": verdict.retry_after})
                return
            emit("thinking", {"status": "Processing your query..."})
            emit(
                "status",
                {"message": f"Retrieving documents using {strategy} strategy..."},
            )

            result = chat_service.process_chat(
                query=query,
                strategy=strategy,
                session_id=session_id,
                model=model,
                private=private,
                user_id=_sid_user_id(),
            )
            response_text = result["result"]["response"]

            chunk_size = settings.websocket_chunk_size
            for index in range(0, len(response_text), chunk_size):
                emit(
                    "response_chunk",
                    {"chunk": response_text[index : index + chunk_size]},
                )
                socketio.sleep(settings.websocket_chunk_delay_seconds)

            emit(
                "response_complete",
                {
                    "query": query,
                    "response": result["result"]["response"],
                    "sources": result["result"].get("sources", []),
                    "strategy": strategy,
                    "num_documents": result["result"].get("num_documents", 0),
                    "metadata": result["result"].get("metadata", {}),
                    "api_chain_trace": result["result"].get("api_chain_trace", []),
                },
            )
        except QuotaExceeded as exc:
            emit("error", {"message": exc.verdict.message, "retry_after": exc.verdict.retry_after})
        except PermissionError:
            emit("error", {"message": "Session not found"})
        except ValueError as exc:
            emit("error", {"message": str(exc)})
        except Exception as exc:
            logger.exception("Error in websocket chat handler")
            emit("error", {"message": str(exc)})

    @socketio.on("get_history")
    def handle_get_history(data):
        session_id = (data or {}).get("session_id")
        if not session_id:
            emit("error", {"message": "session_id is required"})
            return

        session_data = chat_service.get_session(session_id, _sid_user_id())
        if session_data is None:
            emit("error", {"message": "Session not found"})
            return

        emit(
            "history", {"session_id": session_id, "messages": session_data["messages"]}
        )

    return app, socketio
