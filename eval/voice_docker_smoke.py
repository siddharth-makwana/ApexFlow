"""Voice + Opik tracing inside the Docker image (apexflow:voice), with auth ON like the real container:
log in with a seeded test account, get a voice ticket, speak one question over the WebSocket, expect spoken audio back,
then find the voice_turn trace in Opik (the container reaches Opik at host.docker.internal:5173).
Result: eval/results/voice-docker-smoke.json. Secrets are read from the environment / ~/.apexflow-demo-users.env, never printed."""
from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.voice_bench import CLIPS, Call, read_wav  # noqa: E402

NAME, PORT, OPIK = "apexflow-voice-smoke", 7870, "http://localhost:5173/api"


def seed_users() -> str:
    for line in (Path.home() / ".apexflow-demo-users.env").read_text().splitlines():
        if line.startswith("export SEED_USERS="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit("SEED_USERS not found")


def opik_traces() -> list:
    pid = next(p["id"] for p in requests.get(f"{OPIK}/v1/private/projects", params={"name": "apexflow-live"}, timeout=10).json()["content"]
               if p["name"] == "apexflow-live")
    for _ in range(5):
        r = requests.get(f"{OPIK}/v1/private/traces", params={"project_id": pid, "size": 100}, timeout=20)
        if r.ok and "content" in r.json():
            return r.json()["content"]
        time.sleep(3)
    return None  # Opik unreachable / unhealthy: the trace check is reported as not done instead of guessed


def main() -> None:
    subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
    users = seed_users()
    email, pw, _ = users.split(";")[1].split(":")  # a plain test user, not the admin
    env = {"JWT_SECRET": secrets.token_urlsafe(48), "SEED_USERS": users, "COOKIE_SECURE": "false", "VOICE_ENABLED": "true",
           "OPIK_ENABLED": "true", "OPIK_URL": "http://host.docker.internal:5173/api", "GROQ_API_KEY": os.environ["GROQ_API_KEY"],
           "GEMINI_API_KEY": os.environ.get("GEMINI_API_KEY", "")}
    cmd = ["docker", "run", "-d", "--name", NAME, "-p", f"127.0.0.1:{PORT}:7860", "--add-host", "host.docker.internal:host-gateway"]
    for k in env:
        cmd += ["-e", k]  # values come from this process's environment, not the command line
    t0 = time.time()
    subprocess.run(cmd + ["apexflow:voice"], env={**os.environ, **env}, check=True, capture_output=True)
    base = f"http://127.0.0.1:{PORT}"
    out: dict = {"image": "apexflow:voice", "auth_required": True}
    try:
        for _ in range(120):
            try:
                if requests.get(f"{base}/readyz", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(2)
        out["ready_after_s"] = round(time.time() - t0)
        out["ticket_without_login_status"] = requests.post(f"{base}/api/voice/ticket", timeout=10).status_code
        s = requests.Session()
        r = s.post(f"{base}/auth/login", json={"email": email, "password": pw}, timeout=15)
        out["login_status"] = r.status_code
        prior = opik_traces()
        before = {t["id"] for t in (prior or [])}
        c = Call(base, http=s)
        c.send_json({"type": "config", "model": "groq-gpt-oss"})
        eos = c.stream(read_wav(CLIPS / "c01-samantha.wav"), stop_on="audio")
        first = c.wait("audio", 40, after=eos)
        end = c.wait("turn_end", 60, after=eos)
        out["first_audio_after_end_of_speech_ms"] = round((first[0] - eos) * 1000) if first else None
        out["transcript"] = next((e[2]["text"] for e in c.events if e[1] == "transcript"), "")
        out["spoken"] = " ".join(e[2]["text"] for e in c.events if e[1] == "sentence")
        out["turn_end"] = bool(end)
        c.close()
        time.sleep(2)
        # a used ticket must not work twice
        t = s.post(f"{base}/api/voice/ticket", timeout=10).json()["ticket"]
        from simple_websocket import Client

        Client.connect(f"ws://127.0.0.1:{PORT}/ws/voice?ticket={t}").close()
        c2 = Client.connect(f"ws://127.0.0.1:{PORT}/ws/voice?ticket={t}")
        out["reused_ticket"] = json.loads(c2.receive(timeout=5)).get("code")
        deadline = time.time() + 30
        new = []
        while prior is not None and time.time() < deadline and not new:
            new = [t for t in (opik_traces() or []) if t["id"] not in before and t["name"] == "voice_turn"]
            time.sleep(2)
        out["new_voice_traces_in_opik"] = len(new) if prior is not None else "NOT CHECKED (Opik query failed)"
        if new:
            h = "http://localhost:5173/api/v1/private/spans"
            pid = next(p["id"] for p in requests.get(f"{OPIK}/v1/private/projects", params={"name": "apexflow-live"}).json()["content"])
            out["span_names"] = sorted(sp["name"] for sp in requests.get(h.replace("localhost:5173/api", "localhost:5173/api"),
                                                                         params={"project_id": pid, "trace_id": new[0]["id"], "size": 100}).json()["content"])
    finally:
        out["container_logs_tail"] = subprocess.run(["docker", "logs", "--tail", "6", NAME], capture_output=True, text=True).stdout[-600:]
        subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)  # my own container, by name
    (ROOT / "eval/results/voice-docker-smoke.json").write_text(json.dumps({k: v for k, v in out.items() if k != "container_logs_tail"}, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
