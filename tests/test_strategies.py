"""Step 6: per-chat retrieval strategies, implemented natively (no EncouRAGe). Each one returns an answer with citations,
switching changes what runs, and access tags, caching and the voice call still apply to every strategy."""
import threading

import pytest
from langchain.schema import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from rag_system.engine import PUBLIC_OWNER, AdvancedRAGEngine, RAGConfig
from rag_system.memory import MemoryService
from rag_system.models import STRATEGY_RERANK, RetrievalStrategy
from tests.auth_helpers import login, make_app
from tests.test_cache import ask, make_service

A, B = "user-a", "user-b"
SECRET = "ZEBRA-4417"
ALL = list(RetrievalStrategy)
NEW = [RetrievalStrategy.BASE, RetrievalStrategy.BM25, RetrievalStrategy.HYBRID_BM25, RetrievalStrategy.RERANKER,
       RetrievalStrategy.HYDE, RetrievalStrategy.SUMMARIZATION]


class FakeReranker:
    """Scores by word overlap: enough to prove the rerank step ran and trimmed to top_k."""

    def __init__(self):
        self.calls = 0

    def predict(self, pairs):
        self.calls += 1
        return [len(set(q.lower().split()) & set(d.lower().split())) for q, d in pairs]


def build(tmp_path, top_k):
    e = AdvancedRAGEngine.__new__(AdvancedRAGEngine)
    e.config = RAGConfig(persist_directory=str(tmp_path / "chroma"), collection_name="strat_test",
                         enable_reranking=True, top_k=top_k)
    e.embeddings = DeterministicFakeEmbedding(size=32)
    e.reranker = FakeReranker()
    e.vector_store = e.bm25_retriever = e.ensemble_retriever = None
    e._indexed_chunks, e.index_version, e._scoped_bm25 = [], 0, {}
    e._scope_lock = threading.Lock()
    e.generate_multi_queries = lambda q, n=3: [q]
    e.decompose_query = lambda q: [q]
    e._hyde_draft = lambda q: "The quarterly refund window is fourteen days after purchase."
    e.memory = MemoryService(mode="off")
    e.extract_entities = lambda t: {"persons": [], "companies": [], "sectors": [], "urls": []}
    public = [Document(page_content=f"Handbook page {i}: holiday policy number {i} and office support hours.",
                       metadata={"source": f"handbook{i}.txt"}) for i in range(12)]
    public.append(Document(page_content="Refund policy: customers may request a refund within fourteen days after purchase.",
                           metadata={"source": "refunds.txt"}))
    e.initialize_with_documents(public)
    e.add_documents(e.chunk_documents([Document(
        page_content=f"Alice's private notes. The launch code word is {SECRET}.",
        metadata={"source": "alice.txt", "type": "uploaded_document", "owner": A})]))
    return e


@pytest.fixture
def eng(tmp_path):
    return build(tmp_path, top_k=4)


@pytest.fixture
def eng_wide(tmp_path):
    return build(tmp_path, top_k=30)  # >= corpus: every chunk the user may see is a candidate, so only access rules can exclude one


def sources(res):
    return [d.metadata.get("source") for d in res.documents]


@pytest.mark.parametrize("strategy", ALL)
def test_every_strategy_returns_cited_documents(eng, strategy):
    res = eng.retrieve_documents("What is the refund policy?", strategy, scope=B)
    assert res.documents and all(s for s in sources(res)), strategy
    assert res.strategy == strategy
    assert len(res.documents) <= eng.config.top_k * 2


@pytest.mark.parametrize("strategy", ALL)
def test_every_strategy_builds_a_prompt_with_numbered_citations(eng, strategy):
    prep = eng.prepare("What is the refund policy?", strategy, False, None, None, B)
    d = eng.describe(prep, strategy)
    assert d["strategy"] == strategy.value and d["sources"], strategy
    assert all(s["source"] for s in d["sources"]) if "source" in d["sources"][0] else True
    if prep.prompt is not None:  # an out-of-corpus question may be declined by the answer gate; this one is in the corpus
        assert "[Document 1]" in prep.prompt


@pytest.mark.parametrize("strategy", ALL)
def test_access_tags_hold_for_every_strategy(eng_wide, strategy):
    eng = eng_wide
    for q in (SECRET, "private notes", "launch code word", "holiday policy"):
        res = eng.retrieve_documents(q, strategy, scope=B)
        assert SECRET not in " ".join(d.page_content for d in res.documents), (strategy, q)
        assert all(d.metadata.get("owner", PUBLIC_OWNER) in (PUBLIC_OWNER, B) for d in res.documents)
    own = eng.retrieve_documents(SECRET, strategy, scope=A)
    assert SECRET in " ".join(d.page_content for d in own.documents), strategy


def test_summarization_returns_original_chunks_not_summaries(eng):
    res = eng.retrieve_documents("refund fourteen days", RetrievalStrategy.SUMMARIZATION, scope=B)
    assert all("| keywords:" not in d.page_content for d in res.documents)  # the model sees real text
    assert "refunds.txt" in sources(res)
    s = AdvancedRAGEngine.extractive_summary("Alpha beta gamma. " * 30, "doc.txt")
    assert s.startswith("doc.txt:") and "keywords:" in s and len(s.split()) < 70
    assert AdvancedRAGEngine.extractive_summary("same text") == AdvancedRAGEngine.extractive_summary("same text")


def test_summary_index_follows_new_documents(eng_wide):
    eng = eng_wide
    eng.retrieve_documents("anything", RetrievalStrategy.SUMMARIZATION, scope=B)
    v = eng.index_version
    eng.add_documents(eng.chunk_documents([Document(page_content="The zebra rotation policy is every ninth day.",
                                                    metadata={"source": "zebra.txt"})]))
    assert eng.index_version != v
    res = eng.retrieve_documents("zebra rotation ninth day", RetrievalStrategy.SUMMARIZATION, scope=B)
    assert "zebra.txt" in sources(res)


def test_bm25_is_keyword_only_and_base_skips_rerank(eng):
    res = eng.retrieve_documents("refund", RetrievalStrategy.BM25, scope=B)
    assert sources(res)[0] == "refunds.txt"  # only the refund chunk contains the word
    calls = eng.reranker.calls
    for s in (RetrievalStrategy.BASE, RetrievalStrategy.BM25, RetrievalStrategy.HYBRID_BM25, RetrievalStrategy.HYDE,
              RetrievalStrategy.SUMMARIZATION):
        eng.retrieve_documents("refund", s, scope=B)
    assert eng.reranker.calls == calls, "strategies without a rerank step must not call the reranker"


def test_reranker_strategy_searches_wide_then_trims_to_top_k(eng):
    res = eng.retrieve_documents("refund policy fourteen days", RetrievalStrategy.RERANKER, scope=B)
    assert eng.reranker.calls == 1 and len(res.documents) == eng.config.top_k
    assert sources(res)[0] == "refunds.txt"  # the cross-encoder put the best passage first
    eng.reranker = None  # reranker model not loaded: still returns top_k, never everything
    assert len(eng.retrieve_documents("refund", RetrievalStrategy.RERANKER, scope=B).documents) <= eng.config.top_k


def test_default_pipeline_is_unchanged(eng):
    assert RetrievalStrategy.from_value(None) == RetrievalStrategy.HYBRID
    assert RetrievalStrategy.from_value("no-such-strategy") == RetrievalStrategy.HYBRID
    for s in (RetrievalStrategy.HYBRID, RetrievalStrategy.SEMANTIC, RetrievalStrategy.MULTI_QUERY, RetrievalStrategy.DECOMPOSED):
        assert s not in STRATEGY_RERANK  # these still follow ENABLE_RERANKING exactly as before
    calls = eng.reranker.calls
    eng.retrieve_documents("refund", RetrievalStrategy.HYBRID, scope=B)
    assert eng.reranker.calls == calls + 1


def test_hyde_searches_with_the_draft_and_falls_back_without_one(eng):
    seen = []
    orig = eng._semantic_retrieval
    eng._semantic_retrieval = lambda q, scope=None, k=None: (seen.append(q) or orig(q, scope, k))
    eng.retrieve_documents("how long do customers get?", RetrievalStrategy.HYDE, scope=B)
    assert "fourteen days" in seen[-1] and seen[-1].startswith("how long do customers get?")
    eng._hyde_draft = lambda q: ""  # the model call failed
    eng.retrieve_documents("how long do customers get?", RetrievalStrategy.HYDE, scope=B)
    assert seen[-1] == "how long do customers get?"


# ---- chat service / API: switching, cache key, voice
def test_strategies_endpoint_lists_every_strategy_with_default_first_in_use(tmp_path):
    app, *_ = make_app(tmp_path)
    c = app.test_client()
    assert login(c, "alice@x.test", "alicepass-12345").status_code == 200
    items = c.get("/api/strategies").get_json()["strategies"]
    assert {i["id"] for i in items} == {s.value for s in RetrievalStrategy}
    assert items[0]["id"] == "hybrid"  # the current pipeline is the first (default) entry of the dropdown
    names = {i["id"]: i["name"] for i in items}
    assert names["base"] == "Base RAG" and names["hyde"] == "HyDE" and "Default" in names["hybrid"]
    assert all(i["description"] for i in items)


def test_chat_switches_strategy_per_request_and_defaults_to_hybrid(tmp_path):
    app, _, service, engine, _ = make_app(tmp_path)
    c = app.test_client()
    login(c, "alice@x.test", "alicepass-12345")
    for s in NEW:
        r = c.post("/api/chat", json={"query": f"question about {s.value}", "strategy": s.value, "use_cache": False})
        assert r.status_code == 200, s
    assert [call["strategy"] for call in engine.calls] == NEW
    c.post("/api/chat", json={"query": "no strategy given", "use_cache": False})
    c.post("/api/chat", json={"query": "bogus strategy", "strategy": "nonsense", "use_cache": False})
    assert [call["strategy"] for call in engine.calls[-2:]] == [RetrievalStrategy.HYBRID] * 2


@pytest.mark.parametrize("strategy", NEW)
def test_cache_key_includes_the_strategy(strategy):
    s = make_service()
    ask(s, "What is the SLA for Tier 2?")
    assert ask(s, "What is the SLA for Tier 2?")["metadata"]["cache_hit"] is True
    other = ask(s, "What is the SLA for Tier 2?", strategy=strategy.value)
    assert other["metadata"]["cache_hit"] is False  # a different strategy never reuses the default's cached answer
    assert ask(s, "What is the SLA for Tier 2?", strategy=strategy.value)["metadata"]["cache_hit"] is True


def test_voice_call_can_pick_a_strategy():
    from rag_system.voice.session import VoiceSession

    import inspect

    src = inspect.getsource(VoiceSession)
    assert 'self.strategy = "hybrid"' in src and "self.chat.stream_chat(clean, self.strategy" in src
