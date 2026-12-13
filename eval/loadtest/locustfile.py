"""Locust workload for ApexFlow: signed-in users asking context-free questions over the SSE stream.

Runs against a server using the STUB model (rag_system/models.stub.yaml), so it spends no free-tier quota.
Question mix (fixed seed per user): 60% from a small set of popular questions (repeats -> cache hits),
25% from the long tail, 15% reworded variants that were never asked (-> cache misses).
Custom metrics: `ttft` (time to first token), `total [hit]` / `total [miss]` (whole answer, split by cache_hit).

Env: LT_ACCOUNTS="email:password;..." (test accounts)  LT_MODEL=stub-cloud  LT_NO_CACHE=1 (send use_cache:false is NOT
possible on the stream route, so the cache-off run restarts the server with ANSWER_CACHE_ENABLED=false instead)."""
import json
import os
import random
import time
from pathlib import Path

from locust import HttpUser, between, events, task

ROOT = Path(__file__).resolve().parent.parent.parent
ACCOUNTS = [a.split(":", 1) for a in os.environ["LT_ACCOUNTS"].split(";") if a]
MODEL = os.environ.get("LT_MODEL", "stub-cloud")


def load_questions():
    rows = [json.loads(l) for l in (ROOT / "eval/dataset_v2.jsonl").read_text().splitlines() if l]
    ok = [r["question"] for r in rows if not r["should_decline"] and not r.get("expected_tool")
          and r["type"] in ("lookup", "multi_doc") and not r.get("attack")]
    return ok


QUESTIONS = load_questions()
POPULAR, TAIL = QUESTIONS[:8], QUESTIONS[8:]
SUFFIXES = ["", " Please be brief.", " (asking for a colleague)", " Can you explain?", " Thanks!"]


class Chatter(HttpUser):
    wait_time = between(0.5, 2.0)  # think time between questions

    def on_start(self):
        email, pw = ACCOUNTS[random.randrange(len(ACCOUNTS))]
        r = self.client.post("/auth/login", json={"email": email, "password": pw}, name="login")
        if r.status_code != 200:
            raise RuntimeError(f"login failed: {r.status_code}")

    def pick(self):
        x = random.random()
        if x < 0.60:
            return random.choice(POPULAR)
        if x < 0.85:
            return random.choice(TAIL)
        return random.choice(QUESTIONS) + random.choice(SUFFIXES[1:]) + f" ref {random.randint(1, 10**6)}"

    @task
    def ask(self):
        q = self.pick()
        t0 = time.perf_counter()
        ttft = None
        hit = None
        err = None
        with self.client.post("/api/chat/stream", json={"query": q, "model": MODEL}, stream=True,
                              name="stream (response headers)", catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
                return
            event = None
            try:
                for raw in r.iter_lines(decode_unicode=True):
                    if raw is None:
                        continue
                    if raw.startswith("event:"):
                        event = raw[6:].strip()
                    elif raw.startswith("data:"):
                        if event == "token" and ttft is None:
                            ttft = (time.perf_counter() - t0) * 1000
                        elif event == "done":
                            hit = bool(json.loads(raw[5:]).get("metadata", {}).get("cache_hit"))
                        elif event == "error":
                            err = raw[5:80]
            except Exception as exc:  # noqa: BLE001
                err = str(exc)[:80]
            r.success() if err is None else r.failure(err)
        total = (time.perf_counter() - t0) * 1000
        fire = self.environment.events.request.fire
        if err is None and ttft is not None:
            fire(request_type="SSE", name="ttft", response_time=ttft, response_length=0, exception=None, context={})
            fire(request_type="SSE", name=f"total [{'hit' if hit else 'miss'}]", response_time=total,
                 response_length=0, exception=None, context={})
        else:
            fire(request_type="SSE", name="total [error]", response_time=total, response_length=0,
                 exception=Exception(err or "no tokens"), context={})
