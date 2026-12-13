"""Ask a few real questions (free Groq tier, through the real engine) with Opik tracing on, then read the traces back
from Opik's REST API and print what is there. Needs Opik running (OPIK_URL, default http://localhost:5173/api) and GROQ_API_KEY.
Result: eval/results/trace-live-check.json"""
import json
import os
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MODELS_CONFIG", str(ROOT / "rag_system/models.public.yaml"))
os.environ["OPIK_ENABLED"] = "true"
OPIK = os.environ.get("OPIK_URL", "http://localhost:5173/api")
os.environ["OPIK_URL"] = OPIK
PROJECT = os.environ.get("OPIK_PROJECT", "apexflow-live")
os.environ["OPIK_PROJECT"] = PROJECT
os.environ["BACKEND_ENABLED"] = "false"
os.environ["PUBLIC_DEMO"] = "false"

from rag_system.config import AppSettings  # noqa: E402
from rag_system.services.chat_service import ChatService  # noqa: E402


def api(path, **params):
    r = requests.get(f"{OPIK}/v1/private/{path}", params=params, timeout=20)
    r.raise_for_status()
    return r.json()


def main():
    marker = f"live-check-{int(time.time())}"
    s = ChatService(AppSettings(_env_file=None, opik_enabled=True, opik_url=OPIK, opik_project=PROJECT, backend_enabled=False))
    t_start = time.time()
    sid = "trace-check-session"
    qs = [("rest", "What is the SLA for Tier 2 support?"),
          ("stream", "How long does the refund guarantee last?"),
          ("stream-followup", "And for Tier 3?"),
          ("rest-repeat", "What is the SLA for Tier 2 support?")]
    asked = []
    for kind, q in qs:
        t = time.perf_counter()
        if kind.startswith("rest"):
            r = s.process_chat(q, session_id=sid if kind == "rest" else None, model="groq-gpt-oss")
            a = r["result"]["response"]
        else:
            a = ""
            for ev, d in s.stream_chat(q, session_id=sid, model="groq-gpt-oss"):
                if ev == "done":
                    a = d["final_text"]
        asked.append({"kind": kind, "q": q, "ms": round((time.perf_counter() - t) * 1000), "answer": a[:120]})
        print(kind, round((time.perf_counter() - t) * 1000), "ms |", a[:80])
    s.tracer.flush(timeout=30)
    print("tracer stats:", s.tracer.stats())
    time.sleep(3)  # Opik ingests asynchronously
    pj = api("projects", name=PROJECT)["content"]
    pid = next(p["id"] for p in pj if p["name"] == PROJECT)
    out = {"project": PROJECT, "asked": asked, "tracer": s.tracer.stats(), "traces": []}
    traces = api("traces", project_id=pid, size=50)["content"]
    traces = [t for t in traces if t["start_time"] and t["id"]]
    for t in sorted(traces, key=lambda x: x["start_time"]):
        sp = api("spans", project_id=pid, trace_id=t["id"], size=100)["content"]
        out["traces"].append({"trace": t["name"], "input": (t.get("input") or {}).get("query"), "tags": t.get("tags"),
                              "spans": [(x["name"], x["type"], round((x["duration"] or 0))) for x in sorted(sp, key=lambda x: x["start_time"])],
                              "duration_ms": round(t.get("duration") or 0)})
    Path(ROOT / "eval/results/trace-live-check.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out["traces"], indent=1, default=str))


if __name__ == "__main__":
    main()
