"""Smoke / nightly retrieval gate. Deterministic: embeddings + BM25 + cross-encoder, no LLM, no network at run time.

  python eval/smoke.py            # the 'smoke' subset (PR check)
  python eval/smoke.py --full     # every retrieval-relevant case (nightly)
Saves eval/results/runs/<utc>-<name>.json (with git sha) and exits 1 when eval/thresholds.json is violated.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.gate import check, load_thresholds, previous_run  # noqa: E402
from eval.retrieval_eval import build_engine, evaluate_retrieval, load_cases  # noqa: E402
from eval.run_v2 import git_sha  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    name = "full-retrieval" if a.full else "smoke"
    cases = load_cases()
    cases = [c for c in cases if c["type"] in ("lookup", "multi_doc", "unanswerable") and (a.full or c.get("smoke"))]
    res = evaluate_retrieval(build_engine(), cases)
    summary = res["summary"]
    prev = previous_run(name)
    failures = check(name, summary, load_thresholds(), prev)
    if not a.no_save:
        runs = ROOT / "eval/results/runs"
        runs.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        (runs / f"{stamp}-{name}.json").write_text(json.dumps(
            {"name": name, "timestamp": stamp, "git_sha": git_sha(), "summary": summary, "failures": failures, "rows": res["rows"]}, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "by_persona"}, indent=2))
    if failures:
        print("\nREGRESSION GATE FAILED:\n- " + "\n- ".join(failures))
        return 1
    print(f"\nregression gate passed ({len(cases)} cases, previous run: {prev['timestamp'] if prev else 'none'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
