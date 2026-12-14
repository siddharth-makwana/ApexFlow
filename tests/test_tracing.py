import time

import pytest

from rag_system import profiling, tracing
from rag_system.tracing import Tracer
from tests.test_cache import make_service

FAKE_GROQ = "gs" + "k_" + "A1b2C3d4E5f6G7h8I9j0K1l2"


class FakeClient:
    def __init__(self):
        self.traces, self.spans = [], []

    def trace(self, **kw):
        self.traces.append(kw)

    def span(self, **kw):
        self.spans.append(kw)

    def flush(self, timeout=None):
        return True


def traced_service(client=None, answer="Tier 2 answers in 6 hours [Document 1]."):
    client = client or FakeClient()
    s = make_service()
    s._tracer_obj = Tracer(enabled=True, project="apexflow-live", client_factory=lambda: client,
                           sanitize=lambda t: t.replace(FAKE_GROQ, "[redacted]"))

    def query(q, *a, **k):
        with profiling.stage("memory") as h:
            h.set(turns=0)
        with profiling.stage("retrieval") as h:
            h.set(strategy="hybrid", candidates=4, query=q, sources=["a.txt"])
        with profiling.stage("rerank") as h:
            h.set(top_scores=[3.1, 0.2], top_sources=["a.txt"])
        with profiling.stage("llm_call") as h:
            h.set(model="llama-local", input_tokens=120, output_tokens=18, requested="llama-local", fallbacks=[])
        return {"response": answer, "sources": [{"source": "a.txt"}], "api_chain_trace": [], "metadata": {}}

    s._engine.query = query
    return s, client


def test_a_question_becomes_one_trace_with_a_span_per_stage():
    s, c = traced_service()
    s.process_chat("What is the SLA for Tier 2?", use_cache=True)
    assert s.tracer.flush()
    assert len(c.traces) == 1
    t = c.traces[0]
    assert t["name"] == "chat" and t["project_name"] == "apexflow-live" and t["input"] == {"query": "What is the SLA for Tier 2?"}
    assert "6 hours" in t["output"]["answer"] and t["output"]["sources"] == ["a.txt"]
    names = [sp["name"] for sp in c.spans]
    assert names == ["memory", "retrieval", "rerank", "llm_call"]
    assert all(sp["trace_id"] == t["id"] and sp["parent_span_id"] is None for sp in c.spans)
    llm = c.spans[-1]
    assert llm["type"] == "llm" and llm["model"] == "llama-local" and llm["usage"] == {"prompt_tokens": 120, "completion_tokens": 18}
    assert c.spans[1]["output"]["candidates"] == 4 and c.spans[1]["input"] == {"query": "What is the SLA for Tier 2?"}
    assert all(sp["end_time"] >= sp["start_time"] for sp in c.spans)


def test_a_cache_hit_is_traced_too():
    s, c = traced_service()
    s.process_chat("What is the SLA for Tier 2?", use_cache=True)
    s.process_chat("what is the sla for tier 2", use_cache=True)
    s.tracer.flush()
    assert len(c.traces) == 2
    second = c.traces[1]
    assert "cache:exact" in second["tags"]
    spans = [sp for sp in c.spans if sp["trace_id"] == second["id"]]
    assert [sp["name"] for sp in spans] == ["cache_lookup"] and spans[0]["output"]["result"] == "hit"


def test_the_streaming_path_is_traced():
    s, c = traced_service()

    def prepare(*a, **k):
        raise AssertionError("fake engine streams through its own prepare")

    list(s.stream_chat("What is the SLA for Tier 2?"))
    s.tracer.flush()
    assert len(c.traces) == 1 and c.traces[0]["name"] == "chat"
    assert "stream" in c.traces[0]["tags"]


def test_secrets_are_redacted_and_long_text_is_cut_before_it_leaves():
    s, c = traced_service(answer=f"The key is {FAKE_GROQ} " + "x" * 5000)
    s.process_chat("leak?", use_cache=False)
    s.tracer.flush()
    out = c.traces[0]["output"]["answer"]
    assert FAKE_GROQ not in out and len(out) <= tracing.MAX_STR


def test_audio_cookies_and_tokens_are_never_attached():
    t = Tracer(enabled=True)
    cleaned = t._clean({"audio": b"\x00" * 10, "cookie": "a=b", "token": "x", "authorization": "Bearer x",
                        "pcm": b"1", "frame": b"\x01\x02", "transcript": "hello"})
    assert cleaned == {"frame": "<2 bytes omitted>", "transcript": "hello"}


def test_disabled_tracing_does_nothing():
    t = Tracer(enabled=False, client_factory=lambda: (_ for _ in ()).throw(AssertionError("client must not be built")))
    b = t.builder("chat")
    b.span("x", 1.0, 2.0)
    b.finish({})
    assert t._thread is None and t.stats()["sent"] == 0


def test_a_full_queue_drops_traces_instead_of_blocking():
    gate = []

    class Slow(FakeClient):
        def trace(self, **kw):
            while not gate:
                time.sleep(0.01)

    t = Tracer(enabled=True, queue_size=2, client_factory=Slow)
    t0 = time.perf_counter()
    for _ in range(10):
        t.builder("chat").finish({})
    assert time.perf_counter() - t0 < 0.5 and t.dropped >= 6
    gate.append(1)


def test_an_unreachable_opik_never_slows_or_breaks_a_request():
    pytest.importorskip("opik")
    s = make_service()
    s._tracer_obj = Tracer(enabled=True, host="http://127.0.0.1:9/api", project="apexflow-live")
    t0 = time.perf_counter()
    for i in range(5):
        r = s.process_chat(f"question {i} about tier 2", use_cache=False)
        assert r["result"]["response"]
    assert time.perf_counter() - t0 < 2.0  # the fake engine is instant; the closed port must add nothing
    s._tracer_obj.flush(timeout=3)  # whatever happens to the queued traces happens off the request path


def test_uuid7_ids_are_valid_and_time_ordered():
    import uuid
    a = tracing.new_id()
    time.sleep(0.002)
    b = tracing.new_id()
    assert uuid.UUID(a).version == 7 and a < b
