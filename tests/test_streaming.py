import threading
from types import SimpleNamespace

import pytest

from rag_system.config import AppSettings
from rag_system.engine import NO_ANSWER_TEXT, AdvancedRAGEngine, Prepared
from rag_system.llm import NoModelAvailable
from rag_system.llm.langchain_adapter import _ctx
from rag_system.llm.types import Chunk, Usage
from rag_system.memory import MemoryContext
from rag_system.models import RetrievalResult, RetrievalStrategy
from rag_system.services.chat_service import ChatService
from rag_system.storage import InMemorySessionStore, ResponseCache

SPEC = SimpleNamespace(id="llama-local", local=True, cost_per_1k_input=0, cost_per_1k_output=0)
CLOUD = SimpleNamespace(id="groq", local=False, cost_per_1k_input=0, cost_per_1k_output=0)


class FakeRouter:
    def __init__(self, texts, error=None):
        self.registry = SimpleNamespace(default_id="llama-local", get=lambda i: {"llama-local": SPEC, "groq": CLOUD}.get(i))
        self.texts, self.error = texts, error
        self.closed = False
        self.calls = []

    def stream_with_spec(self, messages, model_id=None, *, private=False, temperature=0.7, **kw):
        self.calls.append((model_id, private))
        if self.error:
            raise self.error
        try:
            for i, t in enumerate(self.texts):
                yield SPEC, Chunk(text=t, usage=Usage(10, 3) if i == len(self.texts) - 1 else None)
        finally:
            self.closed = True


class FakeEngine:
    def __init__(self, prompt="PROMPT"):
        self.prompt = prompt
        self.seen_ctx = None
        self.committed = []
        self.memory = SimpleNamespace(has_history=lambda s: False)

    def prepare(self, query, strategy, use_api_chain, session_id, user_id):
        self.seen_ctx = _ctx.get()  # what the tool planner / RegistryLLM would see
        r = RetrievalResult(documents=[], scores=[], query=query, strategy=RetrievalStrategy.HYBRID)
        return Prepared(query=query, search_query=query, rewritten=False, retrieval=r, api_data={},
                        api_trace=[{"tool": "t", "params": {}, "status": "ok"}], prompt=self.prompt,
                        early_answer=None if self.prompt else NO_ANSWER_TEXT, memory=MemoryContext())

    def describe(self, prep, strategy):
        return {"sources": [], "memory": {}, "num_documents": 0}

    finalize_answer = staticmethod(AdvancedRAGEngine.finalize_answer)

    def commit_turn(self, *a):
        self.committed.append(a)


def service(router, engine):
    s = ChatService.__new__(ChatService)
    s._settings = AppSettings(_env_file=None)
    s._router = router
    s._engine = engine
    s._session_store = InMemorySessionStore(max_messages=10)
    s._response_cache = ResponseCache(max_size=4)
    s._engine_lock = threading.Lock()
    s.get_engine = lambda: engine
    return s


def run(gen):
    return list(gen)


def test_event_order_and_canonical_final_text():
    r, e = FakeRouter(["The answer is ", "x. ", "I don't have that information in the provided documents. Sorry!"]), FakeEngine()
    events = run(service(r, e).stream_chat("q", session_id="s"))
    names = [n for n, _ in events]
    assert names == ["tool_call", "sources", "token", "token", "token", "done"]
    done = events[-1][1]
    assert done["final_text"] == NO_ANSWER_TEXT  # raw streamed text differs; client replaces its buffer
    assert done["metadata"]["ttft_ms"] is not None and done["metadata"]["model"]["input_tokens"] == 10
    assert e.committed and r.closed


def test_decline_shortcut_streams_one_token_and_never_calls_the_model():
    r, e = FakeRouter(["never"]), FakeEngine(prompt=None)
    events = run(service(r, e).stream_chat("q"))
    assert [n for n, _ in events][-2:] == ["token", "done"] and r.calls == []


def test_request_context_is_set_inside_the_generator_so_private_mode_holds():
    r, e = FakeRouter(["a"]), FakeEngine()
    gen = service(r, e).stream_chat("q", private=True, model="llama-local")
    assert _ctx.get() is None  # nothing set merely by creating the generator
    run(gen)
    assert e.seen_ctx is not None and e.seen_ctx.private is True and e.seen_ctx.model_id == "llama-local"
    assert r.calls == [("llama-local", True)]  # the final call is private too


def test_private_with_cloud_model_is_rejected_before_streaming():
    with pytest.raises(ValueError, match="Private mode"):
        service(FakeRouter([]), FakeEngine()).stream_chat("q", private=True, model="groq")


def test_abort_closes_provider_stream_and_saves_nothing():
    r, e = FakeRouter(["a"] * 50), FakeEngine()
    s = service(r, e)
    gen = s.stream_chat("q", session_id="sess")
    for _ in range(4):  # tool_call, sources, two tokens
        next(gen)
    gen.close()  # client pressed Stop
    assert r.closed is True
    assert e.committed == []
    assert s._session_store.count() == 0 or not s._session_store.get_session("sess")["messages"]


def test_no_model_available_becomes_an_error_event():
    r, e = FakeRouter([], error=NoModelAvailable("all down")), FakeEngine()
    events = run(service(r, e).stream_chat("q"))
    assert events[-1][0] == "error" and "all down" in events[-1][1]["message"]
    assert e.committed == []


def test_empty_query_is_a_plain_value_error():
    with pytest.raises(ValueError):
        service(FakeRouter([]), FakeEngine()).stream_chat("   ")
