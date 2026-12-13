"""Small real-model end-to-end check against the Docker container (uses the free Groq and Gemini tiers: ~4 model calls).

  A: container on :7860 with real GROQ + GEMINI keys.      B: container on :7861 whose GROQ key is invalid (Groq refuses
  it with a 401, so it spends no Groq quota) and whose Gemini key is real: proves the Gemini fallback with real providers.
Credentials are read from ~/.apexflow-demo-users.env (test accounts made by scripts/seed_users.py); nothing is printed or saved
except answers, timings and counters. Results: eval/results/e2e-real-docker.json"""
import json
import re
import time
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
A, B = "http://127.0.0.1:7860", "http://127.0.0.1:7861"


def accounts():
    spec = re.search(r"SEED_USERS='([^']*)'", Path.home().joinpath(".apexflow-demo-users.env").read_text()).group(1)
    out = {}
    for part in spec.split(";"):
        email, _, rest = part.partition(":")
        pw, _, role = rest.rpartition(":")
        out[email.split("@")[0]] = (email, pw)
    return out


def login(base, who):
    s = requests.Session()
    r = s.post(base + "/auth/login", json={"email": who[0], "password": who[1]})
    assert r.status_code == 200, r.status_code
    return s


def chat(s, base, q, **kw):
    t = time.perf_counter()
    r = s.post(base + "/api/chat", json={"query": q, **kw}, timeout=180)
    ms = (time.perf_counter() - t) * 1000
    if r.status_code != 200:
        return {"status": r.status_code, "retry_after": r.headers.get("Retry-After"), "ms": round(ms)}
    res = r.json()["result"]
    m = res["metadata"]
    return {"status": 200, "ms": round(ms), "answer": res["response"], "cache_hit": m.get("cache_hit"), "cache_kind": m.get("cache_kind"),
            "model": m.get("model", {}).get("used"), "fallbacks_used": m.get("model", {}).get("fallbacks_used"),
            "in_tok": m.get("model", {}).get("input_tokens"), "out_tok": m.get("model", {}).get("output_tokens"),
            "sources": [x.get("source") for x in res.get("sources", [])][:3], "guardrails": m.get("guardrails")}


def stream(s, base, q, session_id=None, **kw):
    t0 = time.perf_counter()
    r = s.post(base + "/api/chat/stream", json={"query": q, "session_id": session_id, **kw}, stream=True, timeout=180)
    if r.status_code != 200:
        return {"status": r.status_code, "retry_after": r.headers.get("Retry-After")}
    ttft, ev, tokens, done, text = None, None, 0, None, ""
    for raw in r.iter_lines(decode_unicode=True):
        if raw.startswith("event:"):
            ev = raw[6:].strip()
        elif raw.startswith("data:"):
            d = json.loads(raw[5:])
            if ev == "token":
                tokens += 1
                text += d["text"]
                ttft = ttft if ttft is not None else (time.perf_counter() - t0) * 1000
            elif ev == "done":
                done = d
            elif ev == "error":
                return {"status": 200, "error": d}
    m = (done or {}).get("metadata", {})
    return {"status": 200, "ttft_ms": round(ttft) if ttft else None, "total_ms": round((time.perf_counter() - t0) * 1000), "token_events": tokens,
            "answer": (done or {}).get("final_text", text), "cache_hit": m.get("cache_hit"), "cache_kind": m.get("cache_kind"),
            "model": m.get("model", {}).get("used"), "fallbacks_used": m.get("model", {}).get("fallbacks_used"),
            "memory": m.get("memory"), "in_tok": m.get("model", {}).get("input_tokens"), "out_tok": m.get("model", {}).get("output_tokens")}


def counters(base, admin):
    text = admin.get(base + "/metrics").text
    out = {}
    for line in text.splitlines():
        if line.startswith(("apexflow_llm_calls_total{", "apexflow_cache_events_total{", "apexflow_rate_limited_total{", "apexflow_llm_tokens_total{")):
            k, v = line.rsplit(" ", 1)
            if float(v):
                out[k] = float(v)
    return out


def main():
    acc = accounts()
    res = {"date": time.strftime("%Y-%m-%d %H:%M"), "note": "real Groq + Gemini free tiers through the Docker image"}
    admin_a = login(A, acc["admin"])
    t1 = login(A, acc["tester1"])
    res["models"] = [m["id"] for m in t1.get(A + "/api/models").json()["models"]]

    q1 = "What are ApexFlow's core collaboration hours?"
    res["q1_first"] = chat(t1, A, q1)
    res["q1_repeat"] = chat(t1, A, q1)

    sid = t1.post(A + "/api/session").json()["session_id"]
    res["stream_turn1"] = stream(t1, A, "What is the SLA for Tier 2 support?", sid)
    res["stream_followup"] = stream(t1, A, "And for Tier 3?", sid)
    sid2 = t1.post(A + "/api/session").json()["session_id"]
    res["stream_turn1_replay_new_session"] = stream(t1, A, "What is the SLA for Tier 2 support?", sid2)

    # rate limit: repeats of a cached question cost no model call but still count against the per-user window
    burst = [chat(t1, A, q1)["status"] for _ in range(8)]
    res["rate_limit_burst_cached_repeats"] = dict(Counter(burst))
    res["rate_limit_burst_retry_after"] = chat(t1, A, q1).get("retry_after")
    res["counters_A"] = counters(A, admin_a)

    admin_b, t2 = login(B, acc["admin"]), login(B, acc["tester2"])
    res["fallback_stream"] = stream(t2, B, "How long does the refund guarantee last?")
    res["counters_B"] = counters(B, admin_b)
    Path(ROOT / "eval/results/e2e-real-docker.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
