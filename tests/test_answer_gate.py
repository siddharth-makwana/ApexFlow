from types import SimpleNamespace

from rag_system.engine import NO_ANSWER_TEXT, AdvancedRAGEngine, RAGConfig
from rag_system.memory import MemoryService
from rag_system.models import RetrievalResult, RetrievalStrategy


def make_engine(reranker=True):
    e = AdvancedRAGEngine.__new__(AdvancedRAGEngine)
    e.config = RAGConfig(min_relevance_score=0.0, hard_irrelevance_score=-8.0, max_missing_term_fraction=0.0)
    e.reranker = object() if reranker else None
    e.memory = MemoryService(mode="off")
    e.llm = None
    return e


def result(scores, text="x"):
    docs = [SimpleNamespace(page_content=text, metadata={"source": "d"}) for _ in scores]
    return RetrievalResult(documents=docs, scores=scores, query="q", strategy=RetrievalStrategy.HYBRID)


def test_irrelevant_chunks_and_no_tool_data_declines_without_calling_llm():
    # llm is None: any attempt to call the model would raise, so this proves it is skipped
    assert make_engine().generate_response("q", result([-9.5, -12.0]), {}) == NO_ANSWER_TEXT


def test_empty_tool_results_do_not_count_as_evidence():
    assert make_engine().generate_response("q", result([-9.5]), {"team_insights(name=x)": []}) == NO_ANSWER_TEXT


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


def test_weak_but_on_topic_question_is_not_declined():
    # "refund policy" scores about -6 on the cross-encoder yet the chunk text covers it
    from langchain_core.language_models.fake import FakeListLLM

    e = make_engine()
    e.llm = FakeListLLM(responses=["30 days"])
    out = e.generate_response("What is the refund policy?", result([-6.0], "Refund Requests: 30-day policy"), {})
    assert out == "30 days"


def test_weak_score_with_missing_topic_word_is_declined():
    out = make_engine().generate_response(
        "Does ApexFlow have an office in Berlin?", result([-1.8], "Remote work policy for all employees"), {}
    )
    assert out == NO_ANSWER_TEXT


def test_strong_score_always_passes_even_if_a_word_is_missing():
    from langchain_core.language_models.fake import FakeListLLM

    e = make_engine()
    e.llm = FakeListLLM(responses=["ok"])
    assert e.generate_response("What is the SLA for phone support?", result([1.6], "Tier 2 SLA"), {}) == "ok"


def test_default_gate_tolerates_paraphrase_but_not_mostly_missing_topics():
    e = make_engine()
    e.config = RAGConfig()  # tuned defaults: hard -7, missing fraction 0.5
    text = "The company will pay a remote work stipend of $150 toward home internet costs"
    # 'anything' of 5 salient words absent (paraphrase): still grounded
    assert e.is_supported("Does the company pay anything toward my home internet?", [text], [-6.6])
    # 4 of 5 salient words absent: declined
    assert not e.is_supported("Where is the company office in New York? I want to visit", [text], [-5.0])
    assert not e.is_supported("anything", [text], [-7.5])  # below the hard floor
