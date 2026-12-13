"""CPU-only latency proxy for a small free host: real RAG prompts sent straight to Ollama with the GPU off and a
fixed thread count (default 2, like a 2-vCPU free VM). Reports prompt-eval time, generation speed and total time.

Apple-silicon cores are faster than typical cloud vCPUs, but other jobs on the machine (Docker) compete for the CPU,
so report the load next to the numbers. Usage: python eval/bench_cpu_only.py --model llama3.2:3b --threads 2 --n 6
"""
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("API_BASE_URL", "http://127.0.0.1:5099")

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--name", required=True)
a = ap.parse_args()

from rag_system.config import get_settings  # noqa: E402
from rag_system.models import RetrievalStrategy  # noqa: E402
from rag_system.services.chat_service import ChatService  # noqa: E402

eng = ChatService(get_settings()).get_engine()
cases = [json.loads(l) for l in (ROOT / "eval/dataset_v2.jsonl").read_text().splitlines() if l]
qs = [c["question"] for c in cases if c["type"] in ("lookup", "multi_doc") and not c["should_decline"]][: a.n]
prompts = [p.prompt for p in (eng.prepare(q, RetrievalStrategy.HYBRID, False) for q in qs) if p.prompt]
rows = []
for i, pr in enumerate(prompts):
    r = requests.post("http://localhost:11434/api/generate", timeout=900, json={
        "model": a.model, "prompt": pr, "stream": False,
        "options": {"num_gpu": 0, "num_thread": a.threads, "num_ctx": 4096, "temperature": 0}}).json()
    row = {"prompt_tokens": r["prompt_eval_count"], "prompt_eval_s": r["prompt_eval_duration"] / 1e9,
           "gen_tokens": r["eval_count"], "gen_tok_per_s": r["eval_count"] / max(1e-9, r["eval_duration"] / 1e9),
           "total_s": r["total_duration"] / 1e9, "load_s": r["load_duration"] / 1e9}
    rows.append(row)
    print(i, {k: round(v, 2) for k, v in row.items()}, flush=True)
warm = rows[1:] if len(rows) > 1 else rows  # first call includes model load
summary = {"model": a.model, "threads": a.threads, "n": len(rows), "first_call_total_s": round(rows[0]["total_s"], 1),
           "warm_total_s_p50": round(statistics.median(r["total_s"] for r in warm), 1),
           "warm_prompt_eval_s_p50": round(statistics.median(r["prompt_eval_s"] for r in warm), 1),
           "warm_gen_tok_per_s_p50": round(statistics.median(r["gen_tok_per_s"] for r in warm), 1),
           "mean_prompt_tokens": round(statistics.mean(r["prompt_tokens"] for r in rows)),
           "mean_gen_tokens": round(statistics.mean(r["gen_tokens"] for r in rows))}
(ROOT / f"eval/results/cpuonly-{a.name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
print(json.dumps(summary, indent=2))
