import time

import jwt
import pytest

from tests.auth_helpers import SECRET, login, make_app


@pytest.fixture
def env(tmp_path):
    app, sio, service, engine, settings = make_app(tmp_path)
    return app, sio, service, engine, settings


def client_for(app, email, pw):
    c = app.test_client()
    assert login(c, email, pw).status_code == 200
    return c


def test_login_sets_httponly_cookies_and_no_token_in_body(env):
    app = env[0]
    r = login(app.test_client(), "alice@x.test", "alicepass-12345")
    assert r.status_code == 200
    cookies = r.headers.getlist("Set-Cookie")
    assert any(c.startswith("access_token=") and "HttpOnly" in c and "SameSite=Lax" in c for c in cookies)
    assert any(c.startswith("refresh_token=") and "HttpOnly" in c and "Path=/auth" in c for c in cookies)
    assert "token" not in r.get_data(as_text=True).replace("expires_in", "")


def test_bad_credentials_are_indistinguishable(env):
    app = env[0]
    a = login(app.test_client(), "alice@x.test", "wrong-password-1")
    b = login(app.test_client(), "nobody@x.test", "wrong-password-1")
    assert a.status_code == b.status_code == 401
    assert a.get_json()["error"] == b.get_json()["error"]


def test_no_token_is_401_everywhere_but_health(env):
    app = env[0]
    c = app.test_client()
    assert c.get("/livez").status_code == 200
    for method, path in (("post", "/api/chat"), ("post", "/api/chat/stream"), ("get", "/api/sessions"),
                         ("get", "/api/models"), ("post", "/api/upload"), ("get", "/auth/me")):
        assert getattr(c, method)(path, json={"query": "hi"}).status_code == 401, path


def token_for(app, user_email, **claims):
    store = app.extensions["auth_service"].store
    user = store.get_by_email(user_email)
    base = {"sub": user.id, "role": user.role, "email": user.email, "typ": "access", "iss": "apexflow",
            "iat": int(time.time()), "exp": int(time.time()) + 600}
    base.update(claims)
    return base


@pytest.mark.parametrize("make", [
    lambda c, s: jwt.encode(c, s, algorithm="HS256") + "x",                         # tampered signature
    lambda c, s: jwt.encode({**c, "exp": int(time.time()) - 5}, s, algorithm="HS256"),  # expired
    lambda c, s: jwt.encode(c, "o" * 48, algorithm="HS256"),                         # wrong key
    lambda c, s: jwt.encode({**c, "typ": "refresh"}, s, algorithm="HS256"),          # wrong token type
    lambda c, s: jwt.encode({**c, "iss": "evil"}, s, algorithm="HS256"),             # wrong issuer
    lambda c, s: jwt.encode({**c, "sub": "no-such-user"}, s, algorithm="HS256"),     # unknown user
    lambda c, s: jwt.encode(c, None, algorithm="none"),                              # alg=none
])
def test_bad_access_tokens_are_rejected(env, make):
    app = env[0]
    bad = make(token_for(app, "alice@x.test"), SECRET)
    r = app.test_client().get("/auth/me", headers={"Authorization": f"Bearer {bad}"})
    assert r.status_code == 401


def test_valid_bearer_works_and_role_in_token_cannot_be_forged(env):
    app, _, _, engine, _ = env
    forged = jwt.encode(token_for(app, "alice@x.test", role="admin"), SECRET, algorithm="HS256")
    c = app.test_client()
    h = {"Authorization": f"Bearer {forged}"}
    assert c.get("/auth/me", headers=h).get_json()["user"]["role"] == "user"  # role comes from the DB, not the claim
    assert c.post("/api/upload", headers=h, data={}).status_code == 403


def test_admin_only_routes(env):
    app, _, _, engine, _ = env
    user = client_for(app, "alice@x.test", "alicepass-12345")
    admin = client_for(app, "admin@x.test", "adminpass-12345")
    assert user.post("/api/admin/models/reload").status_code == 403
    assert user.post("/api/upload", data={}).status_code == 403
    assert admin.post("/api/admin/models/reload").status_code == 200
    assert admin.post("/api/upload", data={}).status_code == 400  # allowed through, then "no file"


def test_user_id_in_body_is_ignored(env):
    app, _, _, engine, _ = env
    alice = client_for(app, "alice@x.test", "alicepass-12345")
    bob_id = app.extensions["auth_service"].store.get_by_email("bob@x.test").id
    alice_id = app.extensions["auth_service"].store.get_by_email("alice@x.test").id
    r = alice.post("/api/chat", json={"query": "hi", "user_id": bob_id})
    assert r.status_code == 200
    assert engine.calls[-1]["user_id"] == alice_id


def test_sessions_are_private_to_their_owner(env):
    app, _, _, engine, _ = env
    alice = client_for(app, "alice@x.test", "alicepass-12345")
    bob = client_for(app, "bob@x.test", "bobpass-123456")
    sid = alice.post("/api/session").get_json()["session_id"]
    alice.post("/api/chat", json={"query": "secret plan", "session_id": sid})
    assert alice.get(f"/api/session/{sid}").status_code == 200
    assert bob.get(f"/api/session/{sid}").status_code == 404
    assert bob.delete(f"/api/session/{sid}").status_code == 404
    n = len(engine.calls)
    assert bob.post("/api/chat", json={"query": "x", "session_id": sid}).status_code == 404
    assert bob.post("/api/chat/stream", json={"query": "x", "session_id": sid}).status_code == 404
    assert len(engine.calls) == n  # the engine (memory, facts) was never reached
    assert [s["session_id"] for s in bob.get("/api/sessions").get_json()["sessions"]] == []
    assert alice.delete(f"/api/session/{sid}").status_code == 200


def test_refresh_rotation_and_replay_revokes_the_family(env):
    app = env[0]
    c = app.test_client()
    login(c, "alice@x.test", "alicepass-12345")
    old_refresh = c.get_cookie("refresh_token", path="/auth").value
    assert c.post("/auth/refresh").status_code == 200
    new_refresh = c.get_cookie("refresh_token", path="/auth").value
    assert new_refresh != old_refresh
    # replaying the OLD token (stolen copy) fails and kills the family, including the new token
    thief = app.test_client()
    thief.set_cookie("refresh_token", old_refresh, path="/auth")
    assert thief.post("/auth/refresh").status_code == 401
    assert c.post("/auth/refresh").status_code == 401


def test_logout_revokes_refresh(env):
    app = env[0]
    c = app.test_client()
    login(c, "alice@x.test", "alicepass-12345")
    rt = c.get_cookie("refresh_token", path="/auth").value
    assert c.post("/auth/logout").status_code == 200
    other = app.test_client()
    other.set_cookie("refresh_token", rt, path="/auth")
    assert other.post("/auth/refresh").status_code == 401


def test_open_signup_is_closed_by_default(env):
    app = env[0]
    r = app.test_client().post("/auth/register", json={"email": "eve@x.test", "password": "evepass-123456"})
    assert r.status_code == 403
    assert login(app.test_client(), "eve@x.test", "evepass-123456").status_code == 401


def test_signup_can_be_enabled_for_self_hosters(tmp_path):
    app = make_app(tmp_path, allow_registration=True)[0]
    r = app.test_client().post("/auth/register", json={"email": "eve@x.test", "password": "evepass-123456"})
    assert r.status_code == 201 and r.get_json()["user"]["role"] == "user"  # never admin


def test_login_is_throttled_and_spoofed_forwarded_for_does_not_help(tmp_path):
    app = make_app(tmp_path, login_attempts_per_ip=3, login_attempts_per_email=100)[0]
    c = app.test_client()
    codes = [login(c, "alice@x.test", "bad-password-1").status_code for _ in range(3)]
    assert codes == [401, 401, 401]
    spoofed = c.post("/auth/login", json={"email": "alice@x.test", "password": "bad-password-1"},
                     headers={"X-Forwarded-For": "9.9.9.9"})
    assert spoofed.status_code == 429 and int(spoofed.headers["Retry-After"]) > 0


def test_forwarded_for_uses_the_hop_our_proxy_appended(tmp_path):
    app = make_app(tmp_path, login_attempts_per_ip=2, login_attempts_per_email=100, trusted_proxy_hops=1)[0]
    c = app.test_client()
    # the client lies in the first entry; the proxy appended the real address (1.1.1.1) last
    for i in range(2):
        assert c.post("/auth/login", json={"email": "a@x.test", "password": "p" * 12},
                      headers={"X-Forwarded-For": f"10.0.0.{i}, 1.1.1.1"}).status_code == 401
    assert c.post("/auth/login", json={"email": "a@x.test", "password": "p" * 12},
                  headers={"X-Forwarded-For": "10.0.0.99, 1.1.1.1"}).status_code == 429
    # a different real client is unaffected
    assert c.post("/auth/login", json={"email": "a@x.test", "password": "p" * 12},
                  headers={"X-Forwarded-For": "10.0.0.1, 2.2.2.2"}).status_code == 401


def test_per_email_lockout(tmp_path):
    app = make_app(tmp_path, login_attempts_per_ip=100, login_attempts_per_email=2)[0]
    c = app.test_client()
    assert [login(c, "alice@x.test", "bad-password-1").status_code for _ in range(2)] == [401, 401]
    assert login(c, "alice@x.test", "alicepass-12345").status_code == 429


def test_cross_site_post_with_cookie_is_refused(env):
    app = env[0]
    c = client_for(app, "alice@x.test", "alicepass-12345")
    assert c.post("/api/chat", json={"query": "hi"}, headers={"Origin": "https://evil.example"}).status_code == 403
    assert c.post("/api/chat", json={"query": "hi"}, headers={"Origin": "http://localhost"}).status_code == 200


def test_deleting_a_user_kills_their_live_token(env):
    app = env[0]
    c = client_for(app, "alice@x.test", "alicepass-12345")
    store = app.extensions["auth_service"].store
    uid = store.get_by_email("alice@x.test").id
    store._db.execute("DELETE FROM users WHERE id=?", (uid,))
    assert c.get("/auth/me").status_code == 401


def test_password_policy_and_hash_is_argon2id(env):
    svc = env[0].extensions["auth_service"]
    with pytest.raises(ValueError):
        svc.create_user("c@x.test", "short", "user")
    assert svc.store.get_by_email("alice@x.test").password_hash.startswith("$argon2id$")


def test_secret_is_required_when_auth_is_on(tmp_path):
    with pytest.raises(ValueError):
        make_app(tmp_path, jwt_secret="short")


def test_public_demo_hides_and_refuses_local_models(tmp_path):
    app, _, service, engine, _ = make_app(tmp_path, public_demo=True, public_demo_model="groq-gpt-oss")
    c = client_for(app, "alice@x.test", "alicepass-12345")
    models = c.get("/api/models").get_json()
    assert models["public_demo"] is True and all(not m["local"] for m in models["models"])
    assert models["default"] == "groq-gpt-oss"
    r = c.post("/api/chat", json={"query": "hi", "model": "llama-local"})
    assert r.status_code == 400 and "public demo" in r.get_json()["error"]
    assert c.post("/api/chat", json={"query": "hi", "private": True}).status_code == 400


def test_socket_refuses_without_token_and_scopes_by_identity(env):
    app, sio, _, engine, _ = env
    anon = sio.test_client(app)
    assert not anon.is_connected()
    c = client_for(app, "alice@x.test", "alicepass-12345")
    ws = sio.test_client(app, flask_test_client=c)
    assert ws.is_connected()
    alice_id = app.extensions["auth_service"].store.get_by_email("alice@x.test").id
    ws.emit("chat_message", {"query": "hello", "session_id": "s-1", "user_id": "someone-else"})
    assert engine.calls[-1]["user_id"] == alice_id
    # bob cannot join or read alice's session
    bob = client_for(app, "bob@x.test", "bobpass-123456")
    bws = sio.test_client(app, flask_test_client=bob)
    bws.emit("get_history", {"session_id": "s-1"})
    assert any(m["name"] == "error" for m in bws.get_received())


def _pdf_like(name="notes.txt", body=b"hello"):
    import io
    return {"file": (io.BytesIO(body), name)}


def test_chat_retrieval_scope_is_the_verified_user(env):
    app, _, _, engine, _ = env
    alice = client_for(app, "alice@x.test", "alicepass-12345")
    alice_id = app.extensions["auth_service"].store.get_by_email("alice@x.test").id
    alice.post("/api/chat", json={"query": "hi", "user_id": "bob-id"})
    assert engine.calls[-1]["scope"] == alice_id


def test_public_demo_only_admins_upload_and_they_publish_shared_docs(env):
    app, _, _, engine, _ = env
    alice = client_for(app, "alice@x.test", "alicepass-12345")
    admin = client_for(app, "admin@x.test", "adminpass-12345")
    assert alice.post("/api/upload", data=_pdf_like(), content_type="multipart/form-data").status_code == 403
    r = admin.post("/api/upload", data=_pdf_like(), content_type="multipart/form-data")
    assert r.status_code == 200 and r.get_json()["visibility"] == "public"
    assert engine.uploads[-1][1] is None  # shared


def test_user_uploads_when_enabled_are_always_private(tmp_path):
    app, _, _, engine, _ = make_app(tmp_path, allow_user_uploads=True)
    alice = client_for(app, "alice@x.test", "alicepass-12345")
    alice_id = app.extensions["auth_service"].store.get_by_email("alice@x.test").id
    for form in ({}, {"visibility": "public"}, {"visibility": "private"}):
        r = alice.post("/api/upload", data={**_pdf_like(), **form}, content_type="multipart/form-data")
        assert r.status_code == 200 and r.get_json()["visibility"] == "private"
        assert engine.uploads[-1][1] == alice_id  # a user cannot publish to everyone


def test_client_ip_check_is_admin_only(env):
    app = env[0]
    assert client_for(app, "alice@x.test", "alicepass-12345").get("/api/admin/client-ip").status_code == 403
    body = client_for(app, "admin@x.test", "adminpass-12345").get(
        "/api/admin/client-ip", headers={"X-Forwarded-For": "1.2.3.4"}).get_json()
    assert body["trusted_proxy_hops"] == 0 and body["computed"] == body["remote_addr"]  # header ignored without a trusted hop
