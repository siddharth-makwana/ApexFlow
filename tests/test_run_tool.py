import pytest

from rag_system.clients.backend_api import BackendApiClient


class Settings:
    api_token = "t"
    api_base_url = "http://x"
    api_timeout_seconds = 1


def client(monkeypatch, seen):
    c = BackendApiClient(Settings())
    monkeypatch.setattr(c, "_safe_get", lambda ep, params=None: (seen.append((ep, params)) or [{"ok": 1}]))
    return c


def test_extra_reason_arg_is_dropped(monkeypatch):
    seen = []
    out = client(monkeypatch, seen).run_tool("consultations", name="Dana", reason="why not")
    assert out == [{"ok": 1}] and seen == [("/api/consultations", {"name": "Dana"})]


def test_unknown_tool_still_rejected(monkeypatch):
    with pytest.raises(ValueError):
        client(monkeypatch, []).run_tool("nope", name="x")


def test_missing_required_arg_still_errors(monkeypatch):
    with pytest.raises(TypeError):
        client(monkeypatch, []).run_tool("team_profile", reason="x")
