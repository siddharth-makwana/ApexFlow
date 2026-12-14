"""p50 latency + per-stage breakdown over 10 /api/chat requests (server on :5055, stub backend on :5099)."""
import statistics, time, requests
url = "http://127.0.0.1:5055/api/chat"
qs = ["What are ApexFlow's core collaboration hours?","What is Dana Whitfield's role?","What does error 3004 mean?",
      "What is the SLA for Tier 2 support?","Where is Northwind Labs located?","How long does the refund guarantee last?",
      "What is the monthly wellness allowance?","What is the maximum trigger payload size?","Which database stores run logs?","What is the mandatory minimum PTO?"]
rows = []
for q in qs:
    t = time.perf_counter()
    r = requests.post(url, json={"query": q, "model": "llama-local"}, timeout=300).json()["result"]
    wall = (time.perf_counter() - t) * 1000
    rows.append((wall, r["metadata"]["timings"], r["metadata"]["api_chain_calls"], r["metadata"]["model"]["output_tokens"]))
walls = [w for w, *_ in rows]
print("wall ms:", [round(w) for w in walls]); print("p50 =", round(statistics.median(walls)), "ms  max =", round(max(walls)))
agg = {}
for _, t, *_ in rows:
    for k, v in t.items(): agg.setdefault(k, []).append((v["ms"], v["calls"]))
for k, v in sorted(agg.items(), key=lambda kv: -statistics.median(x for x, _ in kv[1])):
    print(f"  {k:28} median {statistics.median(x for x,_ in v):8.0f} ms  calls/req {statistics.mean(c for _,c in v):.1f}")
print("tool calls per request:", [r[2] for r in rows], "output tokens:", [r[3] for r in rows])
