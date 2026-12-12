import threading
from collections import OrderedDict
from types import SimpleNamespace

from rag_system.engine import NO_ANSWER_TEXT, AdvancedRAGEngine, RAGConfig
from rag_system.models import RetrievalResult, RetrievalStrategy


def make_engine(reranker=True):
    e = AdvancedRAGEngine.__new__(AdvancedRAGEngine)
    e.config = RAGConfig(min_relevance_score=0.0)
    e.reranker = object() if reranker else None
    e._memories = OrderedDict()
    e._memory_lock = threading.Lock()
    e.llm = None
    return e


def result(scores):
    docs = [SimpleNamespace(page_content="x", metadata={"source": "d"}) for _ in scores]
    return RetrievalResult(documents=docs, scores=scores, query="q", strategy=RetrievalStrategy.HYBRID)


def test_irrelevant_chunks_and_no_tool_data_declines_without_calling_llm():
    # llm is None: any attempt to call the model would raise, so this proves it is skipped
    assert make_engine().generate_response("q", result([-5.0, -9.0]), {}) == NO_ANSWER_TEXT


def test_empty_tool_results_do_not_count_as_evidence():
    assert make_engine().generate_response("q", result([-5.0]), {"team_insights(name=x)": []}) == NO_ANSWER_TEXT


def test_no_reranker_means_no_gate():
    # Without a reranker scores are meaningless, so generation must still run.
    from langchain_core.language_models.fake import FakeListLLM

    e = make_engine(reranker=False)
    e.llm = FakeListLLM(responses=["generated answer"])
    assert e.generate_response("q", result([-5.0]), {}) == "generated answer"


def test_model_decline_is_normalised():
    from langchain_core.language_models.fake import FakeListLLM

    e = make_engine()
    e.llm = FakeListLLM(responses=["Hmm. I don't have that information in the provided documents. Also, PTO exists."])
    assert e.generate_response("q", result([3.0]), {}) == NO_ANSWER_TEXT


def test_lower_ranked_chunks_are_kept_when_top_chunk_is_relevant():
    from langchain_core.language_models.fake import FakeListLLM

    seen = {}

    class Spy(FakeListLLM):
        def _call(self, prompt, *a, **k):
            seen["prompt"] = prompt
            return "answer"

    e = make_engine()
    e.llm = Spy(responses=["answer"])
    e.generate_response("q", result([3.0, -2.5]), {})
    assert "[Document 2]" in seen["prompt"]  # multi-doc needs the second, lower-scored chunk
