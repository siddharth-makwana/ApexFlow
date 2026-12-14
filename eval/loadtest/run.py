"""Orchestrates one load-test run end to end, on this machine, with the stub model only (no free quota used).

  python eval/loadtest/run.py --name cache-on  --users 10 --seconds 90
  python eval/loadtest/run.py --name cache-off --users 10 --seconds 90 --no-cache

It starts its OWN Redis container (name apexflow-loadtest-redis, port 6390; never touches the other containers),
seeds throwaway test accounts in a temp auth DB, starts the real server (gunicorn, one worker, threads) with the
real embedding + reranker models, runs Locust headless, collects Locust's CSV and the server's metrics, then stops
only what it started. Results: eval/results/loadtest-<name>.json. Hardware and machine load go into the file."""
import argparse
import csv
import json
import os
import platform
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent.parent
PY = sys.executable
REDIS_NAME, REDIS_PORT = "apexflow-loadtest-redis", 6390


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def hardware():
    chip = sh(["sysctl", "-n", "machdep.cpu.brand_string"]).stdout.strip() or platform.processor()
    return {"cpu": chip, "cores": os.cpu_count(), "load_avg_1m_at_start": round(os.getloadavg()[0], 1),
            "os": platform.platform(), "note": "shared with Docker containers (Opik, Supabase) and other jobs"}


def metric(text, name, **labels):
    total = 0.0
    for line in text.splitlines():
        if line.startswith(name) and all(f'{k}="{v}"' in line for k, v in labels.items()):
            total += float(line.rsplit(" ", 1)[1])
    return total


def abuse(base, accounts, hw, name):
    """Bursts against the REAL limits (stub model, so no quota is spent). Counts what got through and what was blocked."""
    from concurrent.futures import ThreadPoolExecutor
    from collections import Counter
    out = {"name": name, "hardware": hw, "model": "stub-cloud (no real LLM)"}

    def client(i):
        c = requests.Session()
        r = c.post(base + "/auth/login", json={"email": accounts[i][0], "password": accounts[i][1]})
        assert r.status_code == 200, r.status_code
        return c

    def chat(c, q):
        r = c.post(base + "/api/chat", json={"query": q, "model": "stub-cloud"}, timeout=120)
        return r.status_code, r.headers.get("Retry-After")

    # 1. one user, 60 distinct questions as fast as possible (cache cannot help: every question differs)
    c0 = client(0)
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda i: chat(c0, f"burst question number {i} about escalation policy"), range(60)))
    codes = Counter(code for code, _ in res)
    out["one_user_burst"] = {"sent": 60, "allowed_200": codes[200], "blocked_429": codes[429], "other": {k: v for k, v in codes.items() if k not in (200, 429)},
                             "retry_after_present_on_all_429": all(ra for code, ra in res if code == 429)}
    # 2. five different users from the same IP, 20 distinct questions each: per-IP and global cloud guards
    cs = [client(i) for i in range(1, 5)]
    jobs = [(c, f"multi user burst {k} {j} about travel policy") for k, c in enumerate(cs) for j in range(20)]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda cj: chat(*cj), jobs))
    codes = Counter(code for code, _ in res)
    out["four_users_one_ip_burst"] = {"sent": len(jobs), "allowed_200": codes[200], "blocked_429": codes[429]}
    # 3. password guessing against one account
    codes = Counter(requests.post(base + "/auth/login", json={"email": accounts[0][0], "password": f"wrong-guess-{i}-xxxxx"}).status_code
                    for i in range(30))
    out["password_guessing_30_attempts"] = {"401": codes[401], "429": codes[429]}
    # 4. after the bursts: the right password is also refused for the throttle window (lockout), and nothing leaked
    out["correct_password_during_lockout"] = requests.post(base + "/auth/login", json={"email": accounts[0][0], "password": accounts[0][1]}).status_code
    prom = requests.get(base + "/metrics", headers={"Authorization": "Bearer loadtest-metrics-token"}).text
    out["stub_model_calls_total"] = metric(prom, "apexflow_llm_calls_total")
    out["rate_limited_by_scope"] = {k: metric(prom, "apexflow_rate_limited_total", scope=k) for k in ("user", "ip", "global", "daily_user", "daily_global", "login")}
    (ROOT / f"eval/results/abuse-{name}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--users", type=int, default=10)
    ap.add_argument("--seconds", type=int, default=90)
    ap.add_argument("--spawn-rate", type=float, default=2.0)
    ap.add_argument("--no-cache", action="store_true", help="start the server with the answer cache disabled")
    ap.add_argument("--abuse", action="store_true", help="keep the REAL limits and fire bursts instead of running Locust")
    a = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="apexflow-lt-"))
    accounts = [(f"load{i}@apexflow.test", secrets.token_urlsafe(14)) for i in range(5)]
    port = free_port()
    procs = []
    redis_started = False
    try:
        out = sh(["docker", "run", "-d", "--rm", "--name", REDIS_NAME, "--memory", "96m", "-p",
                  f"127.0.0.1:{REDIS_PORT}:6379", "redis:7.2.4-alpine3.19", "redis-server", "--save", "", "--appendonly", "no"])
        if out.returncode != 0:
            sys.exit(f"could not start Redis: {out.stderr.strip()}")
        redis_started = True
        env = {**os.environ,
               "AUTH_REQUIRED": "true", "JWT_SECRET": secrets.token_urlsafe(48), "MONGO_URI": "memory://",  # in-process fake: the load test must not touch (or need) the real database
               
               "SEED_USERS": ";".join(f"{e}:{p}:user" for e, p in accounts), "REDIS_URL": f"redis://127.0.0.1:{REDIS_PORT}/0",
               "MODELS_CONFIG": str(ROOT / "rag_system/models.stub.yaml"),
               "PUBLIC_DEMO": "false", "METRICS_TOKEN": "loadtest-metrics-token", "LOG_LEVEL": "WARNING",
               "VECTOR_PERSIST_DIRECTORY": str(tmp / "chroma"), "LOG_DIR": str(tmp / "logs"), "UPLOAD_FOLDER": str(tmp / "up"),
               "LLM_TEMPERATURE": "0", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": str(ROOT),
               **({} if a.abuse else {  # capacity run: lift the abuse limits (every client shares 127.0.0.1); --abuse keeps them
                   "RATE_LIMIT_REQUESTS_PER_MINUTE": "1000000", "CHAT_CLOUD_PER_USER_PER_MINUTE": "1000000",
                   "CHAT_CLOUD_PER_IP_PER_MINUTE": "1000000", "CLOUD_GLOBAL_PER_MINUTE": "1000000",
                   "CLOUD_DAILY_PER_USER": "1000000", "CLOUD_DAILY_BUDGET": "1000000",
                   "LOGIN_ATTEMPTS_PER_IP": "1000000", "LOGIN_ATTEMPTS_PER_EMAIL": "1000000",
                   # Redis runs in Docker Desktop behind a port forward on a loaded VM: the 1 s default timed out
                   "REDIS_TIMEOUT_SECONDS": "5"}),
               "ANSWER_CACHE_ENABLED": "false" if a.no_cache else "true"}
        log = open(tmp / "server.log", "w")
        server = subprocess.Popen([PY, "-m", "gunicorn", "rag_system.server:app", "-k", "gthread", "-w", "1", "--threads", "16",
                                   "-b", f"127.0.0.1:{port}", "--timeout", "300", "--log-level", "warning"],
                                  cwd=ROOT, env=env, stdout=log, stderr=log)
        procs.append(server)
        base = f"http://127.0.0.1:{port}"
        for _ in range(240):  # models + index load
            try:
                if requests.get(base + "/readyz", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        else:
            sys.exit(f"server did not become ready; see {tmp / 'server.log'}")

        # one signed-in warm-up so the first measured request does not pay for model warm-up
        s = requests.Session()
        s.post(base + "/auth/login", json={"email": accounts[0][0], "password": accounts[0][1]})
        s.post(base + "/api/chat", json={"query": "warm up question about support", "model": "stub-cloud"})
        hw = hardware()
        if a.abuse:
            return abuse(base, accounts, hw, a.name)
        t_start = time.time()
        csv_prefix = tmp / "lt"
        lt = subprocess.run(
            [PY, "-m", "locust", "-f", str(ROOT / "eval/loadtest/locustfile.py"), "--headless", "--host", base,
             "-u", str(a.users), "-r", str(a.spawn_rate), "-t", f"{a.seconds}s", "--csv", str(csv_prefix), "--only-summary"],
            cwd=ROOT, env={**env, "LT_ACCOUNTS": ";".join(f"{e}:{p}" for e, p in accounts), "LT_MODEL": "stub-cloud"},
            capture_output=True, text=True)
        wall = time.time() - t_start

        stats = {}
        for row in csv.DictReader(open(f"{csv_prefix}_stats.csv")):
            stats[row["Name"]] = {"requests": int(row["Request Count"]), "failures": int(row["Failure Count"]),
                                  "p50_ms": float(row["50%"] or 0), "p95_ms": float(row["95%"] or 0),
                                  "p99_ms": float(row["99%"] or 0), "avg_ms": round(float(row["Average Response Time"] or 0), 1),
                                  "rps": round(float(row["Requests/s"] or 0), 2)}
        prom = requests.get(base + "/metrics", headers={"Authorization": "Bearer loadtest-metrics-token"}).text
        hits = stats.get("total [hit]", {}).get("requests", 0)
        misses = stats.get("total [miss]", {}).get("requests", 0)
        answers = hits + misses
        calls = metric(prom, "apexflow_llm_calls_total", tier="cloud")
        result = {
            "name": a.name, "users": a.users, "seconds": a.seconds, "answer_cache": not a.no_cache, "wall_s": round(wall, 1),
            "hardware": hw, "model": "stub-cloud (150 ms first token, 8 ms/token; no real LLM)",
            "answers": answers, "cache_hits": hits, "cache_hit_rate": round(hits / answers, 3) if answers else 0,
            "model_calls": calls, "model_calls_per_1000_answers": round(calls / answers * 1000, 1) if answers else None,
            "errors": stats.get("total [error]", {}).get("requests", 0), "latency": stats,
            "embedding_cache_hits": metric(prom, "apexflow_cache_events_total", cache="embedding", result="hit"),
            "embedding_cache_misses": metric(prom, "apexflow_cache_events_total", cache="embedding", result="miss"),
            "redis_timeouts_in_server_log": (tmp / "server.log").read_text().count("Timeout reading from socket"),
            "failures": [{"name": r["Name"], "error": r["Error"], "count": int(r["Occurrences"])}
                         for r in csv.DictReader(open(f"{csv_prefix}_failures.csv"))] if (tmp / "lt_failures.csv").exists() else [],
            "locust_exit": lt.returncode,
        }
        (ROOT / f"eval/results/loadtest-{a.name}.json").write_text(json.dumps(result, indent=2))
        keep = ("ttft", "total [hit]", "total [miss]", "stream (response headers)", "login")
        print(json.dumps({k: v for k, v in result.items() if k != "latency"}, indent=1))
        for k in keep:
            if k in stats:
                print(f"{k:28s} n={stats[k]['requests']:5d} fail={stats[k]['failures']:3d} p50={stats[k]['p50_ms']:7.0f} p95={stats[k]['p95_ms']:7.0f} p99={stats[k]['p99_ms']:7.0f} ms")
    finally:
        for p in procs:
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
                try:
                    p.wait(20)
                except subprocess.TimeoutExpired:
                    p.kill()
        if redis_started:
            sh(["docker", "stop", REDIS_NAME])  # only the container this script started, by name


if __name__ == "__main__":
    main()
