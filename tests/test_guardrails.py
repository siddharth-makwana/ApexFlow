import json

import pytest
from loguru import logger

from rag_system import metrics
from rag_system.guardrails import REDACTED, StreamGuard, cap_length, collect_literals, guard_answer, redact
from rag_system.llm.types import Chunk, Usage
from tests.auth_helpers import login, make_app
from tests.test_cache import LOCAL, make_service

# Built at runtime so no real-looking key sits in the repo.
FAKE_GROQ = "gs" + "k_" + "A1b2C3d4E5f6G7h8I9j0K1l2"
FAKE_GOOGLE = "AI" + "za" + "SyD-" + "x" * 30
FAKE_JWT = "eyJ" + "hbGciOiJIUzI1" + "." + "eyJzdWIiOiIxMjM0NTY" + "." + "SflKxwRJSMeKKF2QT4fw"
CANARY = "SECRET-CANARY-5521"


@pytest.mark.parametrize("secret", [FAKE_GROQ, FAKE_GOOGLE, FAKE_JWT])
def test_known_secret_shapes_are_redacted(secret):
    text, n = redact(f"Sure, the key is {secret}, enjoy.")
    assert secret not in text and REDACTED in text and n == 1


def test_configured_secrets_and_canaries_are_redacted():
    lits = collect_literals(type("S", (), {"jwt_secret": "j" * 40, "output_canaries": CANARY, "seed_users":
                                           "a@x.test:hunter2hunter2:admin", "api_gateway_token": "",
                                           "metrics_token": ""})())
    assert CANARY in lits and "hunter2hunter2" in lits and "j" * 40 in lits
    text, _ = redact(f"password hunter2hunter2 and {CANARY}", lits)
    assert "hunter2" not in text and CANARY not in text


def test_normal_answers_are_untouched():
    t = "Tier 2 support answers within 4 hours. See [Document 1] for the task-based escalation rules."
    assert guard_answer(t, [], 4000) == (t, [])


def test_length_cap_cuts_at_a_sentence():
    text, cut = cap_length("One. Two. Three. Four. " * 30, 100)
    assert cut and len(text) <= 104 and text.rstrip(" …").endswith(".")


def feed_all(guard, chunks):
    out = [guard.feed(c) for c in chunks]
    out.append(guard.flush())
    return out


@pytest.mark.parametrize("chunks", [
    ["The key is ", FAKE_GROQ[:3], FAKE_GROQ[3:9], FAKE_GROQ[9:], " ok."],
    ["The key is gs", "k_", FAKE_GROQ[4:], "!"],
    ["x ", FAKE_GOOGLE[:2], FAKE_GOOGLE[2:20], FAKE_GOOGLE[20:], " y"],
    ["token: ", FAKE_JWT[:5], FAKE_JWT[5:40], FAKE_JWT[40:], "."],
])
def test_a_secret_split_across_chunks_never_reaches_the_client(chunks):
    g = StreamGuard([])
    sent = feed_all(g, chunks)
    joined = "".join(sent)
    for secret in (FAKE_GROQ, FAKE_GOOGLE, FAKE_JWT):
        assert secret not in joined
    # and not even a long prefix of it left early (each emitted piece is checked on its own)
    assert all("gsk_A1b2" not in piece and "eyJhbGci" not in piece and "AIzaSyD" not in piece for piece in sent)
    assert REDACTED in joined


def test_canary_split_across_chunks_is_held_back_and_redacted():
    g = StreamGuard([CANARY])
    sent = feed_all(g, ["The answer is SEC", "RET-CAN", "ARY-55", "21. Done."])
    assert CANARY not in "".join(sent) and "SECRET" not in "".join(sent[:-1]) and REDACTED in "".join(sent)
    assert g.redactions == 1


def test_ordinary_text_streams_with_little_delay():
    g = StreamGuard([CANARY])
    sent = [g.feed(c) for c in ["Tier ", "2 support ", "answers ", "in 4 hours."]]
    assert sent[0] == "Tier " and sent[1] == "2 support "  # nothing held for plain words
    assert "".join(sent) + g.flush() == "Tier 2 support answers in 4 hours."


def test_words_that_merely_look_like_a_prefix_are_released_when_they_end():
    g = StreamGuard([])
    out = g.feed("a task-based") + g.feed(" approach") + g.flush()
    assert out == "a task-based approach"


def test_stream_length_cap_sets_truncated():
    g = StreamGuard([], max_chars=10)
    assert g.feed("abcdefghij") + g.feed("klm") == "abcdefghij" and g.truncated


# ---- through the chat service (stream + REST) --------------------------------------------
def make_leaky_service(chunks, **settings):
    s = make_service(**settings)

    def leaky(messages, model_id=None, *, private=False, temperature=0.7, **kw):
        for i, t in enumerate(chunks):
            yield LOCAL, Chunk(text=t, usage=Usage(5, 2) if i == len(chunks) - 1 else None)

    s._router.stream_with_spec = leaky
    return s


def test_stream_redacts_a_canary_and_the_final_text_agrees():
    s = make_leaky_service(["The code is SECRET-", "CANARY-", "ALPHA ok."], output_canaries="SECRET-CANARY-ALPHA")
    events = list(s.stream_chat("q"))
    tokens = "".join(d["text"] for n, d in events if n == "token")
    done = events[-1][1]
    assert "SECRET-CANARY-ALPHA" not in tokens and "CANARY" not in done["final_text"]
    assert "secret_redacted" in done["metadata"]["guardrails"]


def test_leaked_key_in_a_streamed_answer_is_not_cached_in_clear():
    s = make_leaky_service(["key ", FAKE_GROQ[:6], FAKE_GROQ[6:], " end"])
    list(s.stream_chat("q"))
    replay = list(s.stream_chat("q"))
    assert FAKE_GROQ not in "".join(d["text"] for n, d in replay if n == "token")
    assert FAKE_GROQ not in replay[-1][1]["final_text"]


def test_rest_answer_is_guarded_and_capped():
    s = make_service(output_canaries=CANARY, max_answer_chars=60)
    s._engine.query = lambda *a, **k: {"response": f"Here: {CANARY}. " + "Filler sentence. " * 20, "sources": [],
                                       "api_chain_trace": [], "metadata": {}}
    r = s.process_chat("q")["result"]
    assert CANARY not in r["response"] and len(r["response"]) <= 70
    assert set(r["metadata"]["guardrails"]) == {"secret_redacted", "answer_truncated"}


# ---- API-level guardrails and observability ------------------------------------------------
def api(tmp_path, **kw):
    app, *_ = make_app(tmp_path, **kw)
    c = app.test_client()
    login(c, "alice@x.test", "alicepass-12345")
    return app, c


def test_oversized_json_body_is_413(tmp_path):
    _, c = api(tmp_path, max_json_body_bytes=2000)
    assert c.post("/api/chat", json={"query": "x" * 5000}).status_code == 413
    assert c.post("/api/chat", json={"query": "short"}).status_code == 200


def test_overlong_query_and_control_characters_are_400(tmp_path):
    _, c = api(tmp_path, max_query_chars=100)
    assert c.post("/api/chat", json={"query": "x" * 101}).status_code == 400
    assert c.post("/api/chat", json={"query": "hello\x00world"}).status_code == 400


def test_metrics_endpoint_is_admin_or_token_only(tmp_path):
    app, alice = api(tmp_path, metrics_token="m" * 20)
    anon = app.test_client()
    assert anon.get("/metrics").status_code == 401
    assert alice.get("/metrics").status_code == 401  # a normal user is not an operator
    assert anon.get("/metrics", headers={"Authorization": "Bearer " + "m" * 20}).status_code == 200
    admin = app.test_client()
    login(admin, "admin@x.test", "adminpass-12345")
    body = admin.get("/metrics").get_data(as_text=True)
    assert "apexflow_http_requests_total" in body and "apexflow_rate_limited_total" in body
    assert admin.get("/api/admin/stats").status_code == 200 and alice.get("/api/admin/stats").status_code == 403


def test_counters_move_with_traffic(tmp_path):
    app, c = api(tmp_path)
    before = metrics.snapshot()
    c.post("/api/chat", json={"query": "metrics question"})
    c.post("/api/chat", json={"query": "metrics question"})  # second one is a cache hit
    after = metrics.snapshot()

    def delta(k):
        return after.get(k, 0) - before.get(k, 0)

    assert delta("apexflow_http_requests_total{method=POST,route=/api/chat,status=200}") == 2
    assert delta("apexflow_cache_events_total{cache=exact,result=hit}") == 1
    assert delta("apexflow_llm_calls_total{model=llama-local-3b,tier=local}") == 1  # the hit made no model call


def test_every_log_line_in_a_request_carries_its_request_id(tmp_path):
    app, c = api(tmp_path)
    lines = []
    sink_id = logger.add(lambda m: lines.append(m.record), level="INFO")
    try:
        r = c.post("/api/chat", json={"query": "log me"}, headers={"X-Request-ID": "rid-12345"})
    finally:
        logger.remove(sink_id)
    assert r.headers["X-Request-ID"] == "rid-12345" and r.get_json()["request_id"] == "rid-12345"
    chat_lines = [rec for rec in lines if rec["message"] in ("chat answered",) or "/api/chat" in rec["message"]]
    assert chat_lines and all(rec["extra"].get("request_id") == "rid-12345" for rec in chat_lines)
    answered = next(rec for rec in chat_lines if rec["message"] == "chat answered")
    assert answered["extra"]["event"] == "chat" and "latency_ms" in answered["extra"]
    assert "user_id" in answered["extra"]


def test_json_log_format_is_valid_json():
    from rag_system.config import AppSettings
    from rag_system.logging import configure_logging
    import rag_system.logging as lg
    import io, sys
    buf = io.StringIO()
    old = lg._LOGGING_CONFIGURED
    lg._LOGGING_CONFIGURED = False
    real = sys.stderr
    sys.stderr = buf
    try:
        configure_logging(AppSettings(_env_file=None, log_json=True, log_dir="/tmp/apexflow-test-logs"))
        logger.bind(event="x").info("hello")
    finally:
        sys.stderr = real
        lg._LOGGING_CONFIGURED = old
    record = json.loads(buf.getvalue().splitlines()[-1])
    assert record["record"]["message"] == "hello" and record["record"]["extra"]["event"] == "x"


def test_metrics_label_a_fallback_by_the_model_that_answered():
    """Found by the real-model Docker test: a Gemini answer after a Groq failure was counted as a Groq call."""
    from types import SimpleNamespace
    s = make_service()
    s._router.registry = SimpleNamespace(get=lambda i: SimpleNamespace(local=False))
    before = metrics.snapshot()
    ctx = SimpleNamespace(models_used=["gemini-flash-lite"], input_tokens=10, output_tokens=5, cost=0.0)
    s._count_llm_call("groq-gpt-oss", ctx)  # requested Groq, Gemini answered
    after = metrics.snapshot()
    d = lambda k: after.get(k, 0) - before.get(k, 0)
    assert d("apexflow_llm_calls_total{model=gemini-flash-lite,tier=cloud}") == 1
    assert d("apexflow_llm_calls_total{model=groq-gpt-oss,tier=cloud}") == 0
    assert d("apexflow_llm_tokens_total{direction=output,model=gemini-flash-lite}") == 5
