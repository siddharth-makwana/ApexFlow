import threading
from collections import OrderedDict

from langchain_core.language_models.fake import FakeListLLM

from rag_system.engine import AdvancedRAGEngine, RAGConfig
from rag_system.models import RetrievalResult, RetrievalStrategy
from types import SimpleNamespace


def engine():
    e = AdvancedRAGEngine.__new__(AdvancedRAGEngine)
    e.config = RAGConfig()
    e.reranker = None
    e._memories = OrderedDict()
    e._memory_lock = threading.Lock()
    e.llm = FakeListLLM(responses=["ok"] * 20)
    return e


def res():
    d = SimpleNamespace(page_content="x", metadata={"source": "d"})
    return RetrievalResult(documents=[d], scores=[1.0], query="q", strategy=RetrievalStrategy.HYBRID)


def history(e, sid):
    return e._memory_for(sid).load_memory_variables({}).get("chat_history", "")


def test_sessions_do_not_see_each_other():
    e = engine()
    e.generate_response("alice secret question", res(), {}, session_id="alice")
    assert "alice secret" in history(e, "alice")
    assert "alice secret" not in history(e, "bob")
    assert history(e, None) == ""


def test_anonymous_requests_leave_no_history():
    e = engine()
    e.generate_response("anon question", res(), {})
    assert history(e, None) == "" and not e._memories


def test_forget_session_clears_history():
    e = engine()
    e.generate_response("hello there", res(), {}, session_id="s")
    e.forget_session("s")
    assert history(e, "s") == ""
