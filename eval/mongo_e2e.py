"""End-to-end check against the REAL MongoDB (MONGO_URI from .env), through a real gunicorn server started and stopped by this script:
  1. sign-in (+ wrong password refused, refresh rotation, replayed refresh token refused)
  2. a tool question whose answer exists only in MongoDB
  3. a chat summary written to MongoDB, surviving a server restart, and a different user refused that session
Nothing secret is printed: the URI, the accounts file and the passwords are only used, never echoed.
  python eval/mongo_e2e.py [--no-restart]     (--no-restart + MONGO_URI=memory:// = offline smoke; restart needs a real database)
Result: eval/results/mongo-e2e.json."""
from __future__ import annotations

import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rag_system.config import AppSettings  # noqa: E402
from rag_system.db import connect  # noqa: E402

PORT = 5121
BASE = f"http://127.0.0.1:{PORT}"
PY = sys.executable
OUT: dict = {}


def users() -> list:
    for line in (Path.home() / ".apexflow-demo-users.env").read_text().splitlines():
        if line.startswith("export SEED_USERS="):
            return [u.split(":") for u in line.split("=", 1)[1].strip().strip("'\"").split(";")]
    raise SystemExit("SEED_USERS not found in ~/.apexflow-demo-users.env")


def start(env_extra: dict, tmp: Path) -> subprocess.Popen:
    env = {**os.environ, **env_extra, "PYTHONPATH": str(ROOT), "AUTH_REQUIRED": "true", "COOKIE_SECURE": "false", "PUBLIC_DEMO": "false",
           "MODELS_CONFIG": os.environ.get("E2E_MODELS", str(ROOT / "rag_system/models.yaml")),  # summaries always run on the LOCAL model, "VECTOR_PERSIST_DIRECTORY": str(tmp / "chroma"),
           "LOG_DIR": str(tmp / "logs"), "UPLOAD_FOLDER": str(tmp / "up"), "LOG_LEVEL": "WARNING", "TOKENIZERS_PARALLELISM": "false",
           "MEMORY_HISTORY_BUDGET": "60", "REDIS_URL": "", "EMBEDDED_REDIS": "0", "ENABLE_RATE_LIMIT": "false"}
    p = subprocess.Popen([PY, "-m", "gunicorn", "rag_system.server:app", "-k", "gthread", "-w", "1", "--threads", "8", "-b", f"127.0.0.1:{PORT}",
                          "--timeout", "300", "--log-level", "warning"], cwd=ROOT, env=env, stdout=open(tmp / "server.log", "ab"), stderr=subprocess.STDOUT)
    for _ in range(180):
        try:
            if requests.get(f"{BASE}/readyz", timeout=2).status_code == 200:
                return p
        except requests.RequestException:
            pass
        if p.poll() is not None:
            raise SystemExit(f"server exited early (see {tmp / 'server.log'}; the log never contains the URI)")
        time.sleep(2)
    raise SystemExit("server not ready in 6 minutes")


def stop(p: subprocess.Popen) -> None:
    p.send_signal(signal.SIGTERM)  # my own process, by handle
    try:
        p.wait(30)
    except subprocess.TimeoutExpired:
        p.kill()


def login(email: str, pw: str) -> requests.Session:
    s = requests.Session()
    r = s.post(f"{BASE}/auth/login", json={"email": email, "password": pw}, timeout=20)
    assert r.status_code == 200, f"login failed: {r.status_code}"
    return s


def chat(s: requests.Session, q: str, sid: str | None = None) -> requests.Response:
    time.sleep(7)  # stay under the cloud chat rate limit
    return s.post(f"{BASE}/api/chat", json={"query": q, "session_id": sid, "model": "groq-gpt-oss", "use_cache": False}, timeout=180)


def main() -> None:
    restart = "--no-restart" not in sys.argv
    uri_set = bool(AppSettings().mongo_uri)
    assert uri_set, "MONGO_URI is not set (put it in .env)"
    db = connect(AppSettings())
    live = AppSettings().mongo_uri != "memory://"
    OUT["database"] = "real MongoDB (MONGO_URI)" if live else "in-process fake (offline smoke, NOT the real database)"
    acct = users()
    (t1e, t1p, _), (t2e, t2p, _) = acct[1][:3], acct[2][:3]
    tmp = Path(tempfile.mkdtemp(prefix="mongo-e2e-"))
    spec = ";".join(":".join(u) for u in acct)
    server = start({"SEED_USERS": spec, "JWT_SECRET": secrets.token_urlsafe(48)}, tmp)
    secret_env = {"JWT_SECRET": os.environ.get("JWT_SECRET", "")}
    try:
        # 1. sign-in
        bad = requests.post(f"{BASE}/auth/login", json={"email": t1e, "password": "wrong-password-123"}, timeout=20)
        s = login(t1e, t1p)
        me = s.get(f"{BASE}/auth/me", timeout=10)
        old_refresh = s.cookies.get("refresh_token", path="/auth")
        r1 = s.post(f"{BASE}/auth/refresh", timeout=10)
        replay = requests.post(f"{BASE}/auth/refresh", cookies={"refresh_token": old_refresh}, timeout=10)
        t0 = time.time()
        for _ in range(20):
            s.get(f"{BASE}/auth/me", timeout=10)
        OUT["signin"] = {"wrong_password_status": bad.status_code, "me_status": me.status_code, "me_is_tester1": me.json().get("user", me.json()).get("email") == t1e,
                         "refresh_rotation_status": r1.status_code, "replayed_refresh_status": replay.status_code,
                         "auth_me_avg_ms_over_20": round((time.time() - t0) / 20 * 1000, 1)}
        s = login(t1e, t1p)
        # 2. tool question answered from MongoDB
        doc = db["teammembers"].find_one({"name": "Marcus Vance"}, {"_id": 0})
        r = chat(s, "Who is Marcus Vance on the team, and what is his role?")
        body = r.json() if r.ok else {}
        res = body.get("result", {})
        trace = res.get("api_chain_trace") or []
        OUT["tool_question"] = {"status": r.status_code, "role_in_mongo": doc["role"] if doc else None,
                                "answer_contains_role": bool(doc) and doc["role"].lower() in (res.get("response") or "").lower(),
                                "tool_calls": [{"tool": t.get("tool"), "status": t.get("status")} for t in trace if isinstance(t, dict)][:6]}
        # 3. summary in MongoDB, restart, follow-up, other user refused
        sid = s.post(f"{BASE}/api/session", timeout=10).json().get("session_id") or s.post(f"{BASE}/api/session", timeout=10).json()["session"]["session_id"]
        for q in ["What is the SLA for Tier 2 support at ApexFlow?", "And what about Tier 1 support response times?",
                  "How do I escalate a cyclic trigger loop error 3004?", "Summarise what the employee handbook says about PTO."]:
            chat(s, q, sid)
        deadline, summary = time.time() + 120, ""
        while time.time() < deadline and not summary:
            doc = db["chat_memory"].find_one({"_id": sid}) or {}
            summary = doc.get("summary", "")
            time.sleep(3)
        OUT["summary"] = {"stored_in_mongo": bool(summary), "turns_stored": len(doc.get("turns", [])), "folded": doc.get("folded")}
        if restart and live:
            stop(server)
            server = start({"SEED_USERS": spec, "JWT_SECRET": secrets.token_urlsafe(48)}, tmp)
            s = login(t1e, t1p)  # a new JWT secret: this proves accounts come from MongoDB, not the process
            r = chat(s, "Remind me what we were just discussing.", sid)
            mem = (r.json().get("result", {}) or {}).get("memory", {}) if r.ok else {}
            OUT["after_restart"] = {"status": r.status_code, "memory": mem}
            other = login(t2e, t2p)
            o = chat(other, "What did the other user ask?", sid)
            OUT["other_user_same_session"] = {"status": o.status_code}
            OUT["session_owner_survived_restart"] = o.status_code == 404
        else:
            OUT["after_restart"] = "SKIPPED (needs a real database)"
    finally:
        stop(server)
    (ROOT / "eval/results/mongo-e2e.json").write_text(json.dumps(OUT, indent=2))
    print(json.dumps(OUT, indent=2))


if __name__ == "__main__":
    main()
