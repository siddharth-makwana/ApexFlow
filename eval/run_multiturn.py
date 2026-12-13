"""Multi-turn eval (no Opik, no judge): scores each turn by expected substrings.

Conversations are LLM-drafted (Claude), not human-verified, from backend/documents.
Modes:  --mode history   session id sent, whatever memory the code has (current behaviour)
        --mode nomemory  no session id on any turn (each turn is independent)
Reports accuracy on follow-up turns (turn >= 2), the ones that need earlier context.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("API_BASE_URL", "http://127.0.0.1:5099")
os.environ.setdefault("API_TIMEOUT_SECONDS", "3")


def passed(turn, answer: str) -> bool:
    a = answer.lower()
    hits = [e.lower() in a for e in turn["expect_any"]]
    return all(hits) if turn["expect_mode"] == "all" else any(hits)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["history", "nomemory"], default="history")
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="llama-local")
    ap.add_argument("--file", default="eval/multiturn.jsonl")
    args = ap.parse_args()

    from rag_system.config import get_settings
    from rag_system.services.chat_service import ChatService

    service = ChatService(get_settings())
    convs = [json.loads(l) for l in (ROOT / args.file).read_text().splitlines() if l]
    results, prompt_tokens = [], []
    for conv in convs:
        sid = str(uuid.uuid4()) if args.mode == "history" else None
        for i, turn in enumerate(conv["turns"]):
            t0 = time.perf_counter()
            r = service.process_chat(turn["q"], session_id=sid, use_cache=False,
                                     model=args.model, private=True)["result"]
            ms = (time.perf_counter() - t0) * 1000
            ok = passed(turn, r["response"])
            m = r.get("metadata", {}).get("model", {})
            results.append({"conv": conv["id"], "turn": i + 1, "ok": ok, "ms": ms,
                            "input_tokens": m.get("input_tokens", 0), "answer": r["response"][:160]})
            prompt_tokens.append((i + 1, m.get("input_tokens", 0)))
            print(f'{conv["id"]} t{i+1} {"PASS" if ok else "FAIL"} {ms:6.0f}ms | {turn["q"][:45]} -> {r["response"][:70]!r}', flush=True)

    fu = [r for r in results if r["turn"] >= 2]
    first = [r for r in results if r["turn"] == 1]
    summary = {
        "name": args.name, "mode": args.mode, "n_turns": len(results),
        "first_turn_accuracy": round(sum(r["ok"] for r in first) / len(first), 3),
        "followup_accuracy": round(sum(r["ok"] for r in fu) / len(fu), 3), "n_followups": len(fu),
        "mean_input_tokens_by_turn": {
            t: round(statistics.mean(x for tt, x in prompt_tokens if tt == t), 1)
            for t in sorted({tt for tt, _ in prompt_tokens})},
        "p50_ms": round(statistics.median(r["ms"] for r in results)),
    }
    out = ROOT / f"eval/results/multiturn-{args.name}.json"
    out.write_text(json.dumps({"summary": summary, "turns": results}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
