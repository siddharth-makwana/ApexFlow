import threading
import time
from types import SimpleNamespace

import fakeredis
import numpy as np
import pytest

from rag_system.cache import AnswerCache, CachedEmbeddings, MemoryKV, RedisKV, same_anchors
from rag_system.config import AppSettings
from rag_system.engine import NO_ANSWER_TEXT, AdvancedRAGEngine, Prepared
from rag_system.llm.types import Chunk, Usage
from rag_system.memory import MemoryContext
from rag_system.models import RetrievalResult, RetrievalStrategy
from rag_system.services.chat_service import ChatService
from rag_system.storage import InMemorySessionStore

LOCAL = SimpleNamespace(id="llama-local", local=True, cost_per_1k_input=0, cost_per_1k_output=0)


class Router:
    def __init__(self):
        self.registry = SimpleNamespace(default_id="llama-local", get=lambda i: LOCAL)
        self.calls = 0

    def stream_with_spec(self, messages, model_id=None, *, private=False, temperature=0.7, **kw):
        self.calls += 1
        yield LOCAL, Chunk(text="Tier 2 support answers in 4 hours. ", usage=Usage(10, 3))


class Engine:
    """Fake engine whose visible corpus depends on who asks, like the real one."""

    def __init__(self):
        self.queries = []
        self.private_docs = {}  # user -> private doc version
        self.public_version = "v1"
        self.facts = {}
        self.history = set()
        self.committed = []
        self.embeddings = None
        self.memory = SimpleNamespace(
            has_history=lambda s: s in self.history,
            context=lambda s, u, q: MemoryContext(facts=self.facts.get(u, [])),
        )

    def corpus_fingerprint(self, scope=None):
        return f"{self.public_version}|{self.private_docs.get(scope, '')}"

    def query(self, q, strategy=None, session_id=None, user_id=None, scope=None, **kw):
        self.queries.append((q, scope))
        extra = f" [private:{self.private_docs[scope]}]" if scope in self.private_docs else ""
        return {"response": f"Answer to {q}{extra}", "sources": [{"source": "a.txt"}], "api_chain_trace": [],
                "metadata": {}}

    def prepare(self, query, strategy, use_api_chain, session_id, user_id, scope=None):
        self.queries.append((query, scope))
        r = RetrievalResult(documents=[], scores=[], query=query, strategy=RetrievalStrategy.HYBRID)
        return Prepared(query=query, search_query=query, rewritten=False, retrieval=r, api_data={}, api_trace=[],
                        prompt="PROMPT", early_answer=None, memory=MemoryContext())

    def describe(self, prep, strategy):
        return {"sources": [{"source": "a.txt", "score": 1.0, "preview": "x"}], "memory": {}, "num_documents": 1,
                "search_query": prep.search_query}

    finalize_answer = staticmethod(AdvancedRAGEngine.finalize_answer)

    def commit_turn(self, *a):
        self.committed.append(a)


def make_service(engine=None, **settings):
    s = ChatService.__new__(ChatService)
    s._settings = AppSettings(_env_file=None, cache_replay_delay_ms=0, **settings)
    s._router = Router()
    s._engine = engine or Engine()
    s._session_store = InMemorySessionStore(max_messages=10)
    s._engine_lock = threading.Lock()
    s._kv = MemoryKV()
    s._answers = None
    s.get_engine = lambda: s._engine
    return s


def ask(s, q, **kw):
    return s.process_chat(q, use_cache=True, **kw)["result"]


def test_exact_hit_skips_the_engine_and_says_so():
    s = make_service()
    first = ask(s, "What is the SLA for Tier 2?")
    second = ask(s, "  what is the SLA for tier 2  ")  # normalised: case, spaces, trailing punctuation
    assert len(s._engine.queries) == 1
    assert first["metadata"]["cache_hit"] is False
    m = second["metadata"]
    assert m["cache_hit"] is True and m["cache_kind"] == "exact" and m["model"]["cost"] == 0
    assert second["response"] == first["response"]


def test_different_model_or_strategy_is_a_different_entry():
    s = make_service()
    ask(s, "q one")
    ask(s, "q one", strategy="semantic")
    assert len(s._engine.queries) == 2


def test_reindex_invalidates_by_changing_the_version():
    s = make_service()
    ask(s, "q one")
    s._engine.public_version = "v2"  # a document was added or re-indexed
    ask(s, "q one")
    assert len(s._engine.queries) == 2


def test_private_document_answer_is_never_served_to_another_user():
    s = make_service(auth_required=True, jwt_secret="x" * 40)
    s._engine.private_docs["alice"] = "alice-doc-1"
    a = ask(s, "What does my contract say?", user_id="alice")
    assert "[private:alice-doc-1]" in a["response"]
    b = ask(s, "What does my contract say?", user_id="bob")
    assert "[private" not in b["response"] and b["metadata"]["cache_hit"] is False
    assert [scope for _, scope in s._engine.queries] == ["alice", "bob"]
    # and alice still gets HER cached answer
    assert ask(s, "What does my contract say?", user_id="alice")["metadata"]["cache_hit"] is True


def test_users_who_see_the_same_corpus_share_cache_entries():
    s = make_service(auth_required=True, jwt_secret="x" * 40)
    ask(s, "What are the support hours?", user_id="alice")
    assert ask(s, "What are the support hours?", user_id="bob")["metadata"]["cache_hit"] is True


def test_uploading_a_private_doc_changes_that_users_key_only():
    s = make_service(auth_required=True, jwt_secret="x" * 40)
    ask(s, "support hours?", user_id="alice")
    ask(s, "support hours?", user_id="bob")
    s._engine.private_docs["alice"] = "alice-doc-1"
    assert ask(s, "support hours?", user_id="alice")["metadata"]["cache_hit"] is False
    assert ask(s, "support hours?", user_id="bob")["metadata"]["cache_hit"] is True


def test_requests_with_history_or_facts_or_tool_data_are_not_cached():
    s = make_service()
    s._engine.history.add("s-1")
    ask(s, "follow up", session_id="s-1")
    ask(s, "follow up", session_id="s-1")
    assert len(s._engine.queries) == 2
    s2 = make_service()
    s2._engine.facts["u"] = ["prefers Tier 2"]
    ask(s2, "q", session_id="s-2", user_id="u")
    ask(s2, "q", session_id="s-2", user_id="u")
    assert len(s2._engine.queries) == 2
    s3 = make_service()
    s3._engine.query = lambda *a, **k: {"response": "live data", "sources": [], "api_chain_trace": [{"tool": "x"}],
                                        "metadata": {}}
    ask(s3, "q"); ask(s3, "q")  # noqa: E702
    assert s3._answers.size() == 0 and len(s3._kv) == 0


def test_cache_hit_still_records_the_turn_and_session():
    s = make_service()
    ask(s, "q", session_id="s-1", user_id="u")
    hit = ask(s, "q", session_id="s-2", user_id="u")  # a new conversation asking the same thing: a hit
    assert hit["metadata"]["cache_hit"] is True and len(s._engine.queries) == 1
    assert [c[0] for c in s._engine.committed] == ["s-2"]  # the hit is remembered as a turn of s-2 (query() commits s-1 itself)
    assert len(s._session_store.get_session("s-2")["messages"]) == 1


def run(gen):
    return list(gen)


def test_stream_miss_then_replay_through_the_same_events():
    s = make_service(cache_replay_chunk_chars=10)
    live = run(s.stream_chat("What is the SLA for Tier 2?"))
    replay = run(s.stream_chat("what is the sla for tier 2"))
    assert [n for n, _ in live][:2] == ["sources", "token"] and live[-1][0] == "done"
    names = [n for n, _ in replay]
    assert names[0] == "sources" and names[-1] == "done" and names.count("token") > 1  # chunked, like a live answer
    assert "".join(d["text"] for n, d in replay if n == "token") == replay[-1][1]["final_text"] == live[-1][1]["final_text"]
    meta = replay[-1][1]["metadata"]
    assert meta["cache_hit"] is True and meta["ttft_ms"] is not None and meta["model"]["used"] == []
    assert s._router.calls == 1 and len(s._engine.queries) == 1  # the model was not called again


def test_stream_replay_does_not_spend_cloud_quota():
    s = make_service()
    spent = []
    s.limits = SimpleNamespace(spend_cloud=lambda u: spent.append(u) or SimpleNamespace(allowed=True))
    s._router.registry = SimpleNamespace(default_id="g", get=lambda i: SimpleNamespace(
        id="g", local=False, cost_per_1k_input=0, cost_per_1k_output=0))
    run(s.stream_chat("q"))
    run(s.stream_chat("q"))
    ask(s, "q")  # REST hit as well
    assert len(spent) == 1


def test_ttl_expires_entries():
    clock = [1000.0]
    kv = MemoryKV(clock=lambda: clock[0])
    c = AnswerCache(kv, ttl_seconds=60, semantic_enabled=False)
    c.put("b", "q", {"response": "a"})
    assert c.get("b", "q").value
    clock[0] += 61
    assert c.get("b", "q").value is None


def test_shared_redis_between_two_services_and_survives_an_outage():
    server = fakeredis.FakeServer()
    r = fakeredis.FakeRedis(server=server, decode_responses=True)
    s1, s2 = make_service(), make_service()
    for s in (s1, s2):
        s.attach_redis(r)
    ask(s1, "shared question")
    assert ask(s2, "shared question")["metadata"]["cache_hit"] is True  # another worker, same cache
    server.connected = False
    ask(s2, "another question")  # Redis down: no exception, just no sharing
    assert s2._engine.queries[-1][0] == "another question"


# ---- semantic cache -----------------------------------------------------------------
VECS = {
    "what is the sla for tier 2 support": [1.0, 0.0, 0.0],
    "how fast does tier 2 support respond": [0.97, 0.2, 0.0],      # paraphrase, cosine ~0.98
    "what is the sla for tier 3 support": [0.99, 0.1, 0.0],        # near-miss, cosine ~0.995 but a different tier
    "what is the holiday policy": [0.0, 1.0, 0.0],
}


def vec(text):
    return VECS[text]


def test_semantic_hit_for_a_paraphrase_but_not_for_an_unrelated_question():
    c = AnswerCache(MemoryKV(), embed=vec, semantic_threshold=0.93)
    c.put("b", "What is the SLA for Tier 2 support?", {"response": "4 hours"})
    hit = c.get("b", "How fast does Tier 2 support respond?")
    assert hit.kind == "semantic" and hit.value["response"] == "4 hours" and hit.similarity > 0.93
    assert c.get("b", "What is the holiday policy?").value is None


def test_anchor_guard_blocks_the_tier_2_vs_tier_3_wrong_hit():
    q2, q3 = "What is the SLA for Tier 2 support?", "What is the SLA for Tier 3 support?"
    unguarded = AnswerCache(MemoryKV(), embed=vec, semantic_threshold=0.93, use_anchor_guard=False)
    unguarded.put("b", q2, {"response": "4 hours"})
    assert unguarded.get("b", q3).kind == "semantic"  # without the guard this is a WRONG answer
    guarded = AnswerCache(MemoryKV(), embed=vec, semantic_threshold=0.93)
    guarded.put("b", q2, {"response": "4 hours"})
    assert guarded.get("b", q3).value is None


def test_anchor_comparison():
    assert same_anchors("SLA for Tier 2 in Berlin?", "sla for tier 2 in berlin")
    assert not same_anchors("limit of 100 users", "limit of 200 users")
    assert not same_anchors("support in Berlin", "support in Paris")
    assert same_anchors("What is the SLA for Tier 2 support?", "How fast does Tier 2 support respond?")


def test_semantic_hits_stay_inside_their_bucket():
    c = AnswerCache(MemoryKV(), embed=vec, semantic_threshold=0.93)
    c.put("bucket-alice", "What is the SLA for Tier 2 support?", {"response": "alice only"})
    assert c.get("bucket-bob", "How fast does Tier 2 support respond?").value is None


# ---- embedding cache ----------------------------------------------------------------
class CountingEmbed:
    def __init__(self):
        self.calls = 0
        self.texts = 0

    def embed_query(self, t):
        self.calls += 1; self.texts += 1  # noqa: E702
        return [float(len(t)), 1.0, 0.5]

    def embed_documents(self, ts):
        self.calls += 1; self.texts += len(ts)  # noqa: E702
        return [[float(len(t)), 1.0, 0.5] for t in ts]


def test_embedding_cache_never_embeds_the_same_text_twice():
    inner = CountingEmbed()
    e = CachedEmbeddings(inner, model_name="m")
    a = e.embed_query("hello world")
    assert e.embed_query("hello world") == a and inner.texts == 1
    docs = e.embed_documents(["x1", "x2", "hello world", "x1"])  # one hit, one duplicate inside the batch
    assert inner.texts == 3 and docs[0] == docs[3]
    assert e.embed_documents(["x1", "x2"]) and inner.texts == 3
    assert e.stats()["hit_rate"] > 0.4


def test_embedding_cache_is_shared_through_redis_and_keyed_by_model():
    r = fakeredis.FakeRedis(decode_responses=True)
    a, b, other = CountingEmbed(), CountingEmbed(), CountingEmbed()
    CachedEmbeddings(a, RedisKV(r), "m").embed_query("shared text")
    CachedEmbeddings(b, RedisKV(r), "m").embed_query("shared text")
    CachedEmbeddings(other, RedisKV(r), "different-model").embed_query("shared text")
    assert (a.texts, b.texts, other.texts) == (1, 0, 1)
    assert np.allclose(CachedEmbeddings(CountingEmbed(), RedisKV(r), "m").embed_query("shared text"), [11.0, 1.0, 0.5])


def test_a_model_outage_answer_is_never_cached():
    """Found by the container smoke test: with no API keys the error text was cached and replayed for 15 minutes."""
    from rag_system.engine import ERROR_ANSWER_TEXT
    s = make_service()
    calls = []

    def failing(q, *a, **k):
        calls.append(q)
        return {"response": ERROR_ANSWER_TEXT, "sources": [], "api_chain_trace": [], "metadata": {}}

    s._engine.query = failing
    ask(s, "What is the SLA for Tier 2?")
    again = ask(s, "What is the SLA for Tier 2?")
    assert len(calls) == 2 and again["metadata"]["cache_hit"] is False  # the outage is retried, not remembered


def test_readiness_reads_the_engines_is_ready_property():
    """Regression: /readyz was always 503 because is_ready (a property on the real engine) was being called."""
    s = make_service()
    s._engine = SimpleNamespace()
    assert AdvancedRAGEngine.is_ready.fget(SimpleNamespace(vector_store=object())) is True  # it IS a property
    s._engine.is_ready = True
    assert s.is_ready() is True
    s._engine.is_ready = False
    assert s.is_ready() is False
