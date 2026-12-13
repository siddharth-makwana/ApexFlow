import pytest

from rag_system.llm.providers import StubProvider
from rag_system.llm.types import ModelSpec
from tests.auth_helpers import make_app


@pytest.fixture
def site(tmp_path):
    root = tmp_path / "dist"
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text("<html>app</html>")
    (root / "assets" / "app.js").write_text("console.log(1)")
    (tmp_path / "secret.txt").write_text("do not serve")
    app, *_ = make_app(tmp_path, static_dir=str(root))
    return app.test_client(), tmp_path


def test_frontend_is_served_without_signing_in(site):
    c, _ = site
    assert c.get("/").get_data(as_text=True) == "<html>app</html>"
    assert c.get("/some/client/route").get_data(as_text=True) == "<html>app</html>"
    js = c.get("/assets/app.js")
    assert js.status_code == 200 and "immutable" in js.headers["Cache-Control"]
    assert c.get("/api/models").status_code == 401  # the API is still behind sign-in


def test_unknown_api_paths_are_404_not_the_page(site):
    c, _ = site
    assert c.get("/api/nothing-here").status_code in (401, 404)
    r = c.get("/auth/nothing-here")
    assert r.status_code in (401, 404) and "<html>" not in r.get_data(as_text=True)


def test_path_traversal_cannot_leave_the_static_folder(site):
    c, _ = site
    for p in ("/../secret.txt", "/assets/../../secret.txt", "/%2e%2e/secret.txt", "/..%2fsecret.txt"):
        assert "do not serve" not in c.get(p).get_data(as_text=True), p


def test_security_headers(site):
    r = site[0].get("/")
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert "frame-ancestors" in r.headers["Content-Security-Policy"]


def test_stub_provider_streams_words_and_usage():
    p = StubProvider("stub", {"first_token_ms": 0, "token_ms": 0, "reply": "alpha beta gamma"})
    spec = ModelSpec(id="s", provider="stub", model="stub", display_name="s", context_window=10)
    chunks = list(p.stream(spec, [{"role": "user", "content": "hi"}]))
    assert "".join(c.text for c in chunks) == "alpha beta gamma"
    assert chunks[-1].usage.output_tokens == 3


def test_backend_can_be_disabled(tmp_path):
    from rag_system.config import AppSettings
    from rag_system.services.chat_service import ChatService
    svc = ChatService(AppSettings(_env_file=None, backend_enabled=False, log_dir=str(tmp_path)))
    assert svc._backend_client is None and svc.system_info()["backend_tools"] == []
    assert svc.health()["backend_api_available"] is False
