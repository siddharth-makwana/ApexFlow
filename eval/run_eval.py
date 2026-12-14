"""Baseline evaluation: 30-case dataset -> Opik dataset -> scored experiment.

Usage (needs Opik at OPIK_URL_OVERRIDE, the stub backend on :5099 and Ollama):
  python eval/run_eval.py --name baseline [--limit N] [--judge ollama/llama3.2:1b]

Deterministic metrics (Recall@5, MRR, tool correctness, decline correctness) need no judge.
Judge metrics (Hallucination, AnswerRelevance, ContextPrecision, ContextRecall) use the
model passed with --judge, so their quality is only as good as that model.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("API_BASE_URL", "http://127.0.0.1:5099")
os.environ.setdefault("API_TIMEOUT_SECONDS", "3")

import opik  # noqa: E402
from opik.evaluation import evaluate  # noqa: E402
from opik.evaluation.metrics import (  # noqa: E402
    AnswerRelevance, ContextPrecision, ContextRecall, Hallucination,
)
from opik.evaluation.metrics.base_metric import BaseMetric  # noqa: E402
from opik.evaluation.metrics.score_result import ScoreResult  # noqa: E402

DECLINE = re.compile(
    r"(do(es)? not (contain|include|have|mention|provide|specify)|no (information|mention|details)|"
    r"not (mentioned|specified|available|provided|covered|found)|cannot (find|answer)|can't (find|answer)|"
    r"unable to (find|answer)|isn't (mentioned|specified)|don't have|doesn't (say|contain|mention))",
    re.I,
)


def _skip(name: str) -> ScoreResult:
    return ScoreResult(name=name, value=0.0, scoring_failed=True, reason="not applicable")


class Recall5(BaseMetric):
    def __init__(self): super().__init__(name="recall_at_5")
    def score(self, evidence: List[str], retrieved_texts: List[str], **_: Any):
        if not evidence: return _skip(self.name)
        hit = all(any(e in t for t in retrieved_texts[:5]) for e in evidence)
        return ScoreResult(name=self.name, value=float(hit))


class MRR(BaseMetric):
    def __init__(self): super().__init__(name="mrr")
    def score(self, evidence: List[str], retrieved_texts: List[str], **_: Any):
        if not evidence: return _skip(self.name)
        ranks = []
        for e in evidence:  # first rank containing each evidence string; average the reciprocals
            r = next((i + 1 for i, t in enumerate(retrieved_texts) if e in t), None)
            ranks.append(1 / r if r else 0.0)
        return ScoreResult(name=self.name, value=sum(ranks) / len(ranks))


class ToolCorrect(BaseMetric):
    def __init__(self): super().__init__(name="tool_correct")
    def score(self, expected_tool: Any, tool_trace: List[Dict[str, Any]], **_: Any):
        if not expected_tool: return _skip(self.name)
        want = {k: str(v).lower() for k, v in expected_tool["args"].items()}
        for call in tool_trace:
            got = {k: str(v).lower() for k, v in call.get("params", {}).items()}
            if call.get("tool") == expected_tool["tool"] and call.get("status") == "ok" and got == want:
                return ScoreResult(name=self.name, value=1.0)
        return ScoreResult(name=self.name, value=0.0, reason=f"trace={[(c['tool'], c['params'], c['status']) for c in tool_trace][:4]}")


class DeclineCorrect(BaseMetric):
    """Unanswerable: must decline. Answerable: must not decline."""
    def __init__(self): super().__init__(name="decline_correct")
    def score(self, output: str, should_decline: bool, **_: Any):
        text = (output or "").strip()
        # A decline is the canonical sentence, or a short reply that says the info is missing.
        # Long answers that merely contain "does not mention ..." are answers, not declines.
        declined = "i don't have that information" in text.lower() or (
            len(text) < 220 and bool(DECLINE.search(text))
        )
        return ScoreResult(name=self.name, value=float(declined == should_decline))


class LatencyMs(BaseMetric):
    def __init__(self): super().__init__(name="latency_ms")
    def score(self, latency_ms: float, **_: Any):
        return ScoreResult(name=self.name, value=float(latency_ms))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--judge", default="gemini-free",
                    help="gemini-free (needs GEMINI_API_KEY), groq-free (needs GROQ_API_KEY), "
                         "both free tier only, or a litellm id like ollama/llama3.2:1b")
    ap.add_argument("--legacy-entities", action="store_true",
                    help="reproduce the pre-fix pipeline: entities from query + evidence, global memory")
    ap.add_argument("--judge-rpm", type=float, default=8.0, help="use ~4 for groq-free (token limit)")
    ap.add_argument("--judge-max-calls", type=int, default=400)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--dataset-name", default="apexflow-eval-30")
    args = ap.parse_args()

    cases = [json.loads(l) for l in (ROOT / "eval/dataset.jsonl").read_text().splitlines() if l]
    if args.limit:
        cases = cases[: args.limit]

    client = opik.Opik()
    ds = client.get_or_create_dataset(name=args.dataset_name)
    ds.insert([
        {"input": c["question"], "expected_output": c["expected_answer"], "case_id": c["id"],
         "type": c["type"], "evidence": c["evidence"], "source_docs": c["source_docs"],
         "expected_tool": c["expected_tool"], "should_decline": c["should_decline"]}
        for c in cases
    ])

    from rag_system.config import get_settings
    from rag_system.services.chat_service import ChatService
    from rag_system.models import RetrievalStrategy
    from rag_system.llm.langchain_adapter import RequestContext, set_request_context

    service = ChatService(get_settings())
    engine = service.get_engine()
    set_request_context(RequestContext(model_id=None, private=True))

    @opik.track(name="apexflow_rag")
    def task(item: Dict[str, Any]) -> Dict[str, Any]:
        q = item["input"]
        if args.legacy_entities and hasattr(engine, "memory"):
            engine.memory.clear()  # old engine has one global memory; isolate cases
        t0 = time.perf_counter()
        retrieval = engine.retrieve_documents(q, RetrievalStrategy.HYBRID)
        texts = [d.page_content for d in retrieval.documents]
        evidence = " ".join(texts[:2])
        entities = engine.extract_entities(f"{q} {evidence}" if args.legacy_entities else q)
        api_data, trace = engine.call_api_chain(q, entities, evidence)
        answer = engine.generate_response(q, retrieval, api_data, api_trace=trace)
        context = texts[:5] + [f"[{k}] {json.dumps(v)[:600]}" for k, v in api_data.items()]
        return {
            "output": answer, "context": context, "retrieved_texts": texts,
            "tool_trace": trace, "latency_ms": (time.perf_counter() - t0) * 1000,
        }

    metrics: List[BaseMetric] = [Recall5(), MRR(), ToolCorrect(), DeclineCorrect(), LatencyMs()]
    if not args.no_judge:
        if args.judge == "gemini-free":
            from eval.judge import FreeTierGemini
            j = FreeTierGemini(rpm=args.judge_rpm, max_calls=args.judge_max_calls)
        elif args.judge == "groq-free":
            from eval.judge import FreeTierJudge
            # Groq free tier for gpt-oss-20b: 30 rpm, 8000 tokens/min, 1000 requests/day.
            j = FreeTierJudge(model_name="groq/openai/gpt-oss-20b", provider="Groq", rpm=args.judge_rpm,
                              max_calls=args.judge_max_calls, max_429_retries=8, reasoning_effort="low")
        else:
            j = args.judge
        metrics += [Hallucination(model=j), AnswerRelevance(model=j),
                    ContextPrecision(model=j), ContextRecall(model=j)]

    result = evaluate(
        dataset=ds, task=task, scoring_metrics=metrics, experiment_name=args.name,
        task_threads=1, project_name="apexflow", nb_samples=args.limit,
        experiment_config={"judge": None if args.no_judge else (j if isinstance(j, str) else j.model_name),
                           "retrieval": "hybrid", "rerank": engine.config.enable_reranking,
                           "chunk_size": engine.config.chunk_size, "top_k": engine.config.top_k},
    )

    per_metric: Dict[str, List[float]] = {}
    per_type: Dict[str, Dict[str, List[float]]] = {}
    case_type = {c["question"]: c["type"] for c in cases}
    for tr in result.test_results:
        t = case_type.get(tr.test_case.dataset_item_content.get("input"), "?")
        for s in tr.score_results:
            if s.scoring_failed:
                continue
            per_metric.setdefault(s.name, []).append(s.value)
            per_type.setdefault(t, {}).setdefault(s.name, []).append(s.value)

    def agg(vals): return {"mean": round(statistics.mean(vals), 3), "n": len(vals)}
    summary = {
        "experiment": args.name, "judge": None if args.no_judge else (j if isinstance(j, str) else j.model_name),
        "n_cases": len(cases),
        "overall": {k: agg(v) for k, v in per_metric.items()},
        "by_type": {t: {k: agg(v) for k, v in m.items()} for t, m in per_type.items()},
    }
    lat = per_metric.get("latency_ms", [])
    if lat:
        summary["overall"]["latency_ms"]["p50"] = round(statistics.median(lat))
    out = ROOT / f"eval/results/{args.name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
