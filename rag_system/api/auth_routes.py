"""/auth endpoints and the request-identity helpers. Tokens live in httpOnly cookies; Authorization: Bearer
(access token) is also accepted for scripts."""
from __future__ import annotations

from http import HTTPStatus
from typing import Callable, Optional
from urllib.parse import urlparse

from flask import Blueprint, Flask, g, jsonify, make_response, request

from rag_system.api.net import client_ip
from rag_system.auth import AuthError, AuthService, Identity
from rag_system.config import AppSettings
from rag_system import metrics

ACCESS_COOKIE = "access_token"
REFRESH_COOKIE = "refresh_token"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def resolve_identity(auth: AuthService, header: str, cookie: Optional[str]) -> Optional[Identity]:
    token = header.split(" ", 1)[1].strip() if header.lower().startswith("bearer ") else cookie
    if not token:
        return None
    try:
        return auth.verify_access(token)
    except AuthError:
        return None


def origin_allowed(settings: AppSettings) -> bool:
    """CSRF belt-and-braces on top of SameSite: an unsafe request that carries an Origin must come from us."""
    origin = request.headers.get("Origin")
    if not origin or request.method in SAFE_METHODS:
        return True
    if origin in settings.cors_origins:
        return True
    return urlparse(origin).netloc == request.host


def build_auth_blueprint(settings: AppSettings, auth: AuthService, error: Callable, limits) -> Blueprint:
    bp = Blueprint("auth", __name__, url_prefix="/auth")

    def _set_cookies(resp, user, refresh: str):
        common = {"httponly": True, "secure": settings.cookie_secure, "samesite": "Lax"}
        resp.set_cookie(ACCESS_COOKIE, auth.issue_access(user), max_age=auth.access_ttl, path="/", **common)
        resp.set_cookie(REFRESH_COOKIE, refresh, max_age=auth.refresh_ttl, path="/auth", **common)
        return resp

    def _clear(resp):
        resp.delete_cookie(ACCESS_COOKIE, path="/")
        resp.delete_cookie(REFRESH_COOKIE, path="/auth")
        return resp

    def _user_json(user_or_identity):
        return {"id": user_or_identity.id, "email": user_or_identity.email, "role": user_or_identity.role}

    @bp.post("/login")
    def login():
        body = request.get_json(silent=True) or {}
        email = str(body.get("email", "")).strip().lower()
        ip = client_ip(request, settings.trusted_proxy_hops)
        for key, limit in ((f"login:ip:{ip}", settings.login_attempts_per_ip),
                           (f"login:email:{email or '-'}", settings.login_attempts_per_email)):
            decision = limits.window(key, limit, 900, critical=True)  # fail closed: this guards password guessing
            if not decision.allowed:
                metrics.RATE_LIMITED.labels(scope="login", tier="auth").inc()
                resp, status = error("Too many login attempts", HTTPStatus.TOO_MANY_REQUESTS)
                resp.headers["Retry-After"] = str(decision.retry_after)
                return resp, status
        try:
            user = auth.authenticate(email, str(body.get("password", "")))
        except AuthError as exc:
            return error(str(exc), HTTPStatus.UNAUTHORIZED)
        resp = make_response(jsonify({"user": _user_json(user), "expires_in": auth.access_ttl}))
        return _set_cookies(resp, user, auth.issue_refresh(user))

    @bp.post("/refresh")
    def refresh():
        try:
            user, new_refresh = auth.rotate_refresh(request.cookies.get(REFRESH_COOKIE, ""))
        except AuthError as exc:
            return _clear(make_response(*error(str(exc), HTTPStatus.UNAUTHORIZED)))
        resp = make_response(jsonify({"user": _user_json(user), "expires_in": auth.access_ttl}))
        return _set_cookies(resp, user, new_refresh)

    @bp.post("/logout")
    def logout():
        auth.revoke_refresh(request.cookies.get(REFRESH_COOKIE, ""))
        return _clear(make_response(jsonify({"success": True})))

    @bp.get("/me")
    def me():
        if g.get("user") is None:
            return error("Unauthorized", HTTPStatus.UNAUTHORIZED)
        return jsonify({"user": _user_json(g.user)})

    @bp.post("/register")
    def register():
        if not settings.allow_registration:
            return error("Sign-up is closed", HTTPStatus.FORBIDDEN)
        body = request.get_json(silent=True) or {}
        try:
            user = auth.create_user(str(body.get("email", "")), str(body.get("password", "")), "user")
        except ValueError as exc:
            return error(str(exc), HTTPStatus.BAD_REQUEST)
        resp = make_response(jsonify({"user": _user_json(user)}), HTTPStatus.CREATED)
        return _set_cookies(resp, user, auth.issue_refresh(user))

    return bp
