"""Prompt tokens per request over a long conversation: full verbatim history vs rolling summary.

Runs one fixed 12-turn conversation per MEMORY_MODE through ChatService (local Ollama, no Opik,
no judge). input_tokens is Ollama's prompt_eval_count. Writes eval/results/tokens-<mode>.json.
Usage: MEMORY_MODE=full|rolling python eval/bench_tokens.py --name full
"""
import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("API_BASE_URL", "http://127.0.0.1:5099")

TURNS = [
    "What is the SLA for Tier 2 support?", "And for Tier 3?", "Which tier handles billing issues?",
    "What is ApexFlow's PTO policy?", "Is there a minimum I have to take?", "How much is the remote office stipend?",
    "And the wellness allowance?", "What does error 5012 mean?", "What about error 4088?",
    "Which database stores workflow execution run logs?", "And which one stores user profiles?",
    "When are the core collaboration hours?",
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--settle", type=float, default=6.0, help="seconds to let background summarising finish")
    ap.add_argument("--model", default="llama-local", help="registry model id (1B: llama-local, 3B: llama-local-3b)")
    a = ap.parse_args()
    from rag_system.config import get_settings
    from rag_system.services.chat_service import ChatService

    st = get_settings()
    svc = ChatService(st)
    sid = str(uuid.uuid4())
    rows = []
    for i, q in enumerate(TURNS, 1):
        r = svc.process_chat(q, session_id=sid, use_cache=False, model=a.model, private=True)["result"]
        m = r["metadata"]
        rows.append({"turn": i, "q": q, "input_tokens": m["model"]["input_tokens"], "declined": r["response"].startswith("I don't have"),
                     "memory": r.get("memory"), "search_query": r.get("search_query")})
        print(i, rows[-1]["input_tokens"], "|", q, "->", r["response"][:50].replace("\n", " "), flush=True)
        time.sleep(a.settle)
    ok = [x["input_tokens"] for x in rows if not x["declined"] and x["input_tokens"]]
    summary = {"name": a.name, "model": a.model, "memory_mode": st.memory_mode, "budget": st.memory_history_budget, "turns": len(rows),
               "answered_turns": len(ok), "mean_input_tokens": round(sum(ok) / max(1, len(ok)), 1),
               "last4_mean_input_tokens": round(sum(x["input_tokens"] for x in rows[-4:] if not x["declined"]) / max(1, len([x for x in rows[-4:] if not x["declined"]])), 1)}
    (ROOT / f"eval/results/tokens-{a.name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))
