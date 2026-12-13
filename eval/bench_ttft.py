"""Time-to-first-token benchmark over the 30 single-turn questions (no Opik, no judge).

--mode rest    POST /api/chat. The reply is not streamed, so TTFT == total time (the "before").
--mode stream  POST /api/chat/stream. TTFT = request sent -> first `token` event (not first SSE byte).
Server: python run.py on :5055 with the stub backend on :5099. Prints p50/p95 of ms.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent


def pct(vals, p):
    vals = sorted(vals)
    k = (len(vals) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def one_rest(base, q, extra, model="llama-local"):
    t0 = time.perf_counter()
    requests.post(f"{base}/api/chat", json={"query": q, "model": model, "private": True, **extra},
                  timeout=300).raise_for_status()
    total = (time.perf_counter() - t0) * 1000
    return {"ttft": total, "total": total}


def one_stream(base, q, extra, model="llama-local"):
    t0 = time.perf_counter()
    ttft = sources = None
    with requests.post(f"{base}/api/chat/stream", stream=True, timeout=300,
                       json={"query": q, "model": model, "private": True, **extra}) as r:
        r.raise_for_status()
        event = None
        for raw in r.iter_lines(decode_unicode=True):
            if raw is None:
                continue
            if raw.startswith("event:"):
                event = raw[6:].strip()
            elif raw.startswith("data:"):
                now = (time.perf_counter() - t0) * 1000
                if event == "sources" and sources is None:
                    sources = now
                if event == "token" and ttft is None:
                    ttft = now
                if event == "done":
                    return {"ttft": ttft if ttft is not None else now, "sources": sources, "total": now,
                            "first_token_seen": ttft is not None}
    raise RuntimeError("stream ended without done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rest", "stream"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", default="http://127.0.0.1:5055")
    ap.add_argument("--model", default="llama-local", help="registry model id (1B: llama-local, 3B: llama-local-3b)")
    ap.add_argument("--extra", default="{}", help="JSON merged into each request body")
    a = ap.parse_args()
    qs = [json.loads(l)["question"] for l in (ROOT / "eval/dataset.jsonl").read_text().splitlines() if l]
    fn = one_rest if a.mode == "rest" else one_stream
    rows = []
    for q in qs:
        rows.append(fn(a.base, q, json.loads(a.extra), a.model))
        print(f'{rows[-1]["ttft"]:8.0f} ms  {q[:60]}', flush=True)
    t = [r["ttft"] for r in rows]
    summary = {"name": a.name, "mode": a.mode, "model": a.model, "n": len(t), "ttft_p50_ms": round(pct(t, 50)),
               "ttft_p95_ms": round(pct(t, 95)), "ttft_mean_ms": round(statistics.mean(t)),
               "total_p50_ms": round(pct([r["total"] for r in rows], 50))}
    (ROOT / f"eval/results/ttft-{a.name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))
