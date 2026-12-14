"""Retrieval ablation on the gold-chunk metrics (deterministic; no LLM, no judge, no Opik).

One engine is built once (models load once) and re-indexed per configuration. Writes
eval/results/ablation.json and eval/ABLATION.md. Caveat printed in the table: the corpus is 3 documents (7 KB),
so absolute scores saturate; only the *differences* between rows carry information.
Usage: python eval/ablation.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.retrieval_eval import build_engine, evaluate_retrieval, load_cases  # noqa: E402

BASE = dict(chunk_size=1000, chunk_overlap=200, top_k=5, enable_reranking=True, hybrid_dense_weight=0.5, hybrid_rrf_c=60)
STUDIES = [
    ("baseline", "baseline (1000/200, k=5, rerank, dense 0.5, c=60)", {}, "hybrid"),
    *[(f"chunk{n}", f"chunk size {n} (overlap 20%)", {"chunk_size": n, "chunk_overlap": n // 5}, "hybrid") for n in (200, 350, 500, 750, 2000)],
    *[(f"k{k}", f"top_k {k}", {"top_k": k}, "hybrid") for k in (3, 8)],
    ("norerank", "reranker off", {"enable_reranking": False}, "hybrid"),
    *[(f"dense{w}", f"fusion weight dense={w} (bm25={round(1 - w, 1)})", {"hybrid_dense_weight": w}, "hybrid") for w in (0.0, 0.3, 0.7, 1.0)],
    # With the reranker on, the fusion only chooses the candidate pool (nearly the whole 11-chunk corpus), so the
    # weights cannot matter. With it off, fusion order is the final order and the weights show up.
    *[(f"nr_dense{w}", f"reranker OFF, fusion dense={w} (bm25={round(1 - w, 1)})", {"enable_reranking": False, "hybrid_dense_weight": w}, "hybrid") for w in (0.0, 0.3, 0.5, 0.7, 1.0)],
    *[(f"rrfc{c}", f"RRF constant c={c}", {"hybrid_rrf_c": c}, "hybrid") for c in (10, 200)],
    ("semantic", "dense only (semantic strategy)", {}, "semantic"),
]
COLS = ["recall@1", "recall@3", "recall@5", "mrr", "prec@5", "gate_false_decline_rate", "gate_unanswerable_caught", "n_chunks"]


def main() -> None:
    cases = load_cases()
    engine, results = None, []
    for key, label, over, strategy in STUDIES:
        cfg = {**BASE, **over}
        engine = build_engine(engine, **cfg)
        res = evaluate_retrieval(engine, cases, strategy)["summary"]
        results.append({"key": key, "label": label, "config": cfg, "strategy": strategy, **{c: res[c] for c in COLS}})
        print(key, {c: res[c] for c in COLS}, flush=True)
    (ROOT / "eval/results/ablation.json").write_text(json.dumps(results, indent=2))
    hdr = "| change | R@1 | R@3 | R@5 | MRR | P@5 | false-decline | unanswerable caught | chunks |\n|---|---|---|---|---|---|---|---|---|\n"
    base = results[0]
    def fmt(v, b=None):
        if v is None:
            return "n/a"
        d = "" if b is None or b == v or not isinstance(v, float) else f" ({v - b:+.2f})"
        return f"{v}{d}"
    body = "".join(f"| {r['label']} | " + " | ".join(fmt(r[c], None if r is base else base[c]) for c in COLS) + " |\n" for r in results)
    note = ("\n36 answerable cases with gold chunks, 13 unanswerable (68-case dataset_v2, Claude-drafted, 0 hand-verified). "
            "The corpus is 3 documents / 7 KB, so a single run saturates (R@5 = 1.0 almost everywhere); read the differences "
            "between rows, not the absolute values, and treat gaps under ~0.03 as noise. P@5 = share of the top 5 that are gold chunks. "
            "Gate columns need reranker scores, so they are n/a with the reranker off. Fusion is weighted reciprocal-rank fusion "
            "(LangChain EnsembleRetriever); 'dense=1.0' and 'bm25=1.0' make it a single retriever.\n")
    (ROOT / "eval/ABLATION.md").write_text("# Retrieval ablation (gold chunk ids, deterministic)\n\n" + hdr + body + note)
    print((ROOT / "eval/ABLATION.md").read_text())


if __name__ == "__main__":
    main()
