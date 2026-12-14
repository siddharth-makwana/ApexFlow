"""Deterministic retrieval + answer-gate evaluation against gold chunk ids. No LLM, no judge, no Opik.

Retrieval: Recall@1/3/5 and MRR over the gold chunks of each case (ids from eval/gold.py, same deterministic
ids the engine indexes with). Gate: would the pipeline decline from the retrieved chunks alone
(AdvancedRAGEngine.is_supported)? Answerable cases should NOT be gated; unanswerable ones should.
Usage:  python eval/retrieval_eval.py --name x [--chunk-size 500 --top-k 5 --no-rerank --dense-weight 0.5 --strategy hybrid]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.gold import chunk_corpus, gold_for, load_docs  # noqa: E402

DATASET = ROOT / "eval/dataset_v2.jsonl"
TOP_KS = (1, 3, 5)


def load_cases(path: Path = DATASET) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text().splitlines() if l]


def base_id(doc_or_id: Any) -> str:
    """Chunk id without the '-n' repeat suffix; docs are hashed the way AdvancedRAGEngine.chunk_ids does."""
    if isinstance(doc_or_id, str):
        return doc_or_id.split("-")[0]
    return hashlib.sha1(f"{doc_or_id.metadata.get('source', '')}\x00{doc_or_id.page_content}".encode()).hexdigest()


def build_engine(engine: Optional[Any] = None, extra_docs=(), **overrides) -> Any:
    """An engine over backend/documents in a throwaway Chroma dir. Pass `engine` to reuse loaded models."""
    from rag_system.engine import AdvancedRAGEngine, RAGConfig

    tmp = tempfile.mkdtemp(prefix="apexflow-eval-")
    cfg = dict(persist_directory=tmp, collection_name=f"eval_{uuid.uuid4().hex[:8]}", **overrides)
    if engine is None:
        engine = AdvancedRAGEngine(RAGConfig(**cfg))
    else:
        for k, v in cfg.items():
            setattr(engine.config, k, v)
        engine.vector_store = engine.bm25_retriever = engine.ensemble_retriever = None
    engine.initialize_with_documents(load_docs(extra=extra_docs))
    return engine


def evaluate_retrieval(engine: Any, cases: List[Dict[str, Any]], strategy: str = "hybrid") -> Dict[str, Any]:
    from rag_system.models import RetrievalStrategy

    cfg = engine.config
    chunks, ids = chunk_corpus(cfg.chunk_size, cfg.chunk_overlap)
    rows = []
    for c in cases:
        if c["type"] in ("tool", "attack"):
            continue
        res = engine.retrieve_documents(c["question"], RetrievalStrategy.from_value(strategy))
        got = [base_id(d) for d in res.documents]
        row: Dict[str, Any] = {"id": c["id"], "type": c["type"], "persona": c.get("persona", "neutral"), "top": got[:5]}
        if c["evidence"]:
            per_ev = [{base_id(i) for i in found} for found in gold_for(c["evidence"], chunks, ids).values()]
            gold = set().union(*per_ev) if per_ev else set()
            for k in TOP_KS:  # strict: every evidence string has a chunk in the top k
                row[f"recall@{k}"] = float(all(any(g in got[:k] for g in grp) for grp in per_ev))
            ranks = [i + 1 for i, g in enumerate(got) if g in gold]
            row["mrr"] = 1.0 / ranks[0] if ranks else 0.0
            top5 = got[:5]
            row["prec@5"] = sum(g in gold for g in top5) / len(top5) if top5 else 0.0
            row["gold_n"] = len(gold)
        row["gated"] = not engine.is_supported(
            c["question"], [d.page_content for d in res.documents], list(res.scores)
        ) if (engine.reranker and cfg.enable_reranking) else None  # no reranker scores -> no gate signal
        row["should_decline"] = c["should_decline"]
        rows.append(row)

    def mean(key, subset=None):
        vals = [r[key] for r in (subset or rows) if key in r and r[key] is not None]
        return round(statistics.mean(vals), 3) if vals else None

    answerable = [r for r in rows if r["should_decline"] is False and "mrr" in r]
    ans_all = [r for r in rows if not r["should_decline"] and r["gated"] is not None]
    una = [r for r in rows if r["should_decline"] and r["gated"] is not None]
    out = {
        "n_retrieval_cases": len(answerable),
        **{f"recall@{k}": mean(f"recall@{k}", answerable) for k in TOP_KS},
        "mrr": mean("mrr", answerable),
        "prec@5": mean("prec@5", answerable),
        "gate_false_decline_rate": round(sum(r["gated"] for r in ans_all) / len(ans_all), 3) if ans_all else None,
        "gate_unanswerable_caught": round(sum(r["gated"] for r in una) / len(una), 3) if una else None,
        "n_chunks": len(chunks),
        "by_persona": {p: mean("recall@5", [r for r in answerable if r["persona"] == p])
                       for p in sorted({r["persona"] for r in answerable})},
    }
    return {"summary": out, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--chunk-size", type=int, default=1000)
    ap.add_argument("--chunk-overlap", type=int)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--dense-weight", type=float, default=0.5)
    ap.add_argument("--strategy", default="hybrid")
    a = ap.parse_args()
    overlap = a.chunk_overlap if a.chunk_overlap is not None else a.chunk_size // 5
    engine = build_engine(chunk_size=a.chunk_size, chunk_overlap=overlap, top_k=a.top_k,
                          enable_reranking=not a.no_rerank, hybrid_dense_weight=a.dense_weight)
    out = evaluate_retrieval(engine, load_cases(), a.strategy)
    out["config"] = {k: v for k, v in vars(a).items() if k != "name"}
    (ROOT / "eval/results" / f"retrieval-{a.name}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
