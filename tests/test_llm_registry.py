import json
import os
import time

import pytest

from rag_system.llm import ModelRegistry, ModelRouter, NoModelAvailable, ProviderError
from rag_system.llm.providers import (
    AnthropicProvider, ModelProvider, OllamaProvider, OpenAICompatProvider,
)
from rag_system.llm.types import Chunk, Usage

YAML = """
default: a
providers:
  p_local: {type: fake}
  p_cloud1: {type: fake}
  p_cloud2: {type: fake}
models:
  - {id: a, provider: p_cloud1, model: m, display_name: A, fallbacks: [b, c]}
  - {id: b, provider: p_cloud2, model: m, display_name: B, fallbacks: [c]}
  - {id: c, provider: p_local,  model: m, display_name: C, local: true}
"""


class FakeProvider(ModelProvider):
    failing = set()  # provider names that raise
    calls = []

    def stream(self, spec, messages, tools=None, temperature=0.7):
        FakeProvider.calls.append(spec.id)
        if self.name in FakeProvider.failing:
            raise ProviderError("503", retryable=True, status=503)
        yield Chunk(text=f"hi from {spec.id}", usage=Usage(10, 5))


@pytest.fixture
def router(tmp_path):
    FakeProvider.failing, FakeProvider.calls = set(), []
    f = tmp_path / "models.yaml"
    f.write_text(YAML)
    return ModelRouter(
        ModelRegistry(f), sleep=lambda s: None, breaker_threshold=2,
        provider_factory=lambda n, c: FakeProvider(n, c),
    ), f


MSG = [{"role": "user", "content": "q"}]


def test_happy_path(router):
    r, _ = router
    assert r.complete(MSG, "a").model_id == "a"


def test_retry_once_then_fallback(router):
    r, _ = router
    FakeProvider.failing = {"p_cloud1"}
    out = r.complete(MSG, "a")
    assert out.model_id == "b" and out.fallbacks_used == ["a"]
    assert FakeProvider.calls[:3] == ["a", "a", "b"]  # exactly one retry


def test_fault_injection_success_rate(router):
    r, _ = router
    FakeProvider.failing = {"p_cloud1", "p_cloud2"}  # both clouds down
    ok = sum(1 for _ in range(20) if r.complete(MSG, "a").text)
    assert ok == 20  # local fallback answered every request


def test_circuit_breaker_skips_failing_provider(router):
    r, _ = router
    FakeProvider.failing = {"p_cloud1"}
    r.complete(MSG, "a")
    r.complete(MSG, "a")  # threshold=2 reached -> breaker open
    FakeProvider.calls.clear()
    r.complete(MSG, "a")
    assert "a" not in FakeProvider.calls


def test_all_down_raises(router):
    r, _ = router
    FakeProvider.failing = {"p_cloud1", "p_cloud2", "p_local"}
    with pytest.raises(NoModelAvailable):
        r.complete(MSG, "a")


def test_private_mode(router):
    r, _ = router
    assert [m["id"] for m in r.available(private=True)] == ["c"]
    with pytest.raises(NoModelAvailable):
        r.complete(MSG, "a", private=True)
    FakeProvider.failing = {"p_cloud1"}
    assert r.complete(MSG, "c", private=True).model_id == "c"
    assert all(m["badge"] in ("Local", "Cloud") for m in r.available())


def test_hot_reload_adds_model_without_code(router):
    r, f = router
    assert r.registry.get("d") is None
    f.write_text(YAML + "  - {id: d, provider: p_cloud1, model: m, display_name: D}\n")
    os.utime(f, (time.time() + 5, time.time() + 5))
    assert r.complete(MSG, "d").model_id == "d"


def test_bad_edit_keeps_previous_config(router):
    r, f = router
    f.write_text("models: [ {{{ not yaml")
    os.utime(f, (time.time() + 5, time.time() + 5))
    assert r.complete(MSG, "a").model_id == "a"


# ---- adapter wire-format tests (no network) --------------------------------
class Resp:
    def __init__(self, lines, status=200):
        self.lines, self.status_code = lines, status

    def iter_lines(self):
        return iter(self.lines)


class Sess:
    def __init__(self, resp):
        self.resp, self.sent = resp, None

    def post(self, url, **kw):
        self.sent = (url, kw)
        return self.resp


def spec(provider="x", tools=True):
    from rag_system.llm.types import ModelSpec
    return ModelSpec(id="m", provider=provider, model="mm", display_name="M", supports_tools=tools)


TOOLS = [{"name": "team_profile", "description": "d", "parameters": {"type": "object"}}]


def test_ollama_tool_call_normalized():
    lines = [json.dumps({"message": {"content": "", "tool_calls": [
        {"function": {"name": "team_profile", "arguments": {"name": "Ann"}}}]}, "done": False}).encode(),
        json.dumps({"message": {"content": ""}, "done": True,
                    "prompt_eval_count": 7, "eval_count": 3}).encode()]
    c = OllamaProvider("o", {}, Sess(Resp(lines))).complete(spec(), MSG, TOOLS)
    assert c.tool_calls[0].name == "team_profile" and c.tool_calls[0].arguments == {"name": "Ann"}
    assert (c.usage.input_tokens, c.usage.output_tokens) == (7, 3)


def test_openai_compat_fragmented_tool_call(monkeypatch):
    monkeypatch.setenv("K", "secret")
    d = lambda o: b"data: " + json.dumps(o).encode()
    lines = [
        d({"choices": [{"delta": {"content": "Hi"}}]}),
        d({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "t1", "function": {"name": "team_profile", "arguments": '{"na'}}]}}]}),
        d({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'me":"Ann"}'}}]}}]}),
        d({"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2}}),
        b"data: [DONE]",
    ]
    s = Sess(Resp(lines))
    c = OpenAICompatProvider("g", {"base_url": "http://h/v1", "api_key_env": "K"}, s).complete(spec(), MSG, TOOLS)
    assert c.text == "Hi" and c.tool_calls[0].arguments == {"name": "Ann"}
    assert s.sent[1]["headers"]["Authorization"] == "Bearer secret"


def test_anthropic_tool_use_and_system_split(monkeypatch):
    monkeypatch.setenv("K", "secret")
    d = lambda o: b"data: " + json.dumps(o).encode()
    lines = [
        d({"type": "message_start", "message": {"usage": {"input_tokens": 9}}}),
        d({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}}),
        d({"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "t", "name": "team_profile"}}),
        d({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"name":"Ann"}'}}),
        d({"type": "message_delta", "usage": {"output_tokens": 6}}),
    ]
    s = Sess(Resp(lines))
    msgs = [{"role": "system", "content": "sys"}] + MSG
    c = AnthropicProvider("a", {"api_key_env": "K"}, s).complete(spec(), msgs, TOOLS)
    body = s.sent[1]["json"]
    assert body["system"] == "sys" and all(m["role"] != "system" for m in body["messages"])
    assert c.text == "ok" and c.tool_calls[0].arguments == {"name": "Ann"}
    assert (c.usage.input_tokens, c.usage.output_tokens) == (9, 6)


def test_429_is_retryable_400_is_not():
    for status, retry in ((429, True), (503, True), (400, False)):
        with pytest.raises(ProviderError) as e:
            OllamaProvider("o", {}, Sess(Resp([], status))).complete(spec(), MSG)
        assert e.value.retryable is retry


def test_missing_api_key_is_not_retryable(monkeypatch):
    monkeypatch.delenv("K", raising=False)
    with pytest.raises(ProviderError) as e:
        OpenAICompatProvider("g", {"base_url": "http://h", "api_key_env": "K"}, Sess(Resp([]))).complete(spec(), MSG)
    assert e.value.retryable is False


# ---- abort handling ----------------------------------------------------------
class ClosableResp(Resp):
    def __init__(self, lines):
        super().__init__(lines)
        self.closed = False

    def close(self):
        self.closed = True


def test_closing_a_stream_closes_the_http_response():
    lines = [json.dumps({"message": {"content": f"t{i}"}, "done": False}).encode() for i in range(50)]
    resp = ClosableResp(lines)
    gen = OllamaProvider("o", {}, Sess(resp)).stream(spec(), MSG)
    next(gen)
    assert resp.closed is False
    gen.close()  # what happens when the client aborts and the SSE generator is closed
    assert resp.closed is True


def test_ollama_gets_the_models_real_context_window():
    s = Sess(Resp([json.dumps({"message": {"content": "x"}, "done": True}).encode()]))
    OllamaProvider("o", {}, s).complete(spec(), MSG)
    assert s.sent[1]["json"]["options"]["num_ctx"] == spec().context_window


def test_router_close_propagates_to_provider(router):
    r, _ = router
    closed = {"n": 0}

    class Gen(FakeProvider):
        def stream(self, spec, messages, tools=None, temperature=0.7):
            try:
                for i in range(100):
                    yield Chunk(text=str(i))
            finally:
                closed["n"] += 1

    r._providers = {}
    r._factory = lambda n, c: Gen(n, c)
    it = r.stream(MSG, "a")
    next(it)
    it.close()
    assert closed["n"] == 1
