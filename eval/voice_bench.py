"""Step 5 voice measurements. Everything here uses SYNTHETIC speech (macOS `say`, two voices, plus a noisy variant), not
recorded humans, so word-error rates are optimistic and are labelled that way in the results.

  python eval/voice_bench.py clips                         # build 16 kHz mono clips under data/voice_bench/
  python eval/voice_bench.py wer                           # local faster-whisper vs Groq Whisper on the same clips
  python eval/voice_bench.py latency --server http://127.0.0.1:5055 --name cloud --model groq-gpt-oss [--stt groq-whisper]
  python eval/voice_bench.py latency --server ... --name local --model llama-local-3b --private
  python eval/voice_bench.py bargein --server ...          # barge-in stop times (control message and VAD paths)
  python eval/voice_bench.py traces                        # count voice traces/spans in Opik
Audio is streamed at real-time pace; the clock for "end of speech to first audio" starts when the last speech frame is sent.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import struct
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CLIPS = ROOT / "data" / "voice_bench"
RESULTS = ROOT / "eval" / "results"
FRAME = 1024  # 512 samples = 32 ms at 16 kHz
FRAME_S = 0.032

ANSWERABLE = ["c01", "c02", "c03", "c04", "c06", "c07", "c10", "c13", "c15", "c16", "p03", "p04", "p12"]
DECLINE = ["c25", "c27", "c30"]
BARGE = ["c14", "c17", "c18", "p10", "c08", "p13"]  # long answers, not used in the latency set (so they are not cache hits)
STT2 = ["c09", "c11", "c12", "p07", "p08", "p09"]  # a second, never-asked set for the cloud speech-to-text run (cache misses)
VOICES = {"samantha": "Samantha", "daniel": "Daniel"}


def cases() -> Dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, open(ROOT / "eval" / "dataset_v2.jsonl"))}


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").copy()


def write_wav(path: Path, pcm: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.astype("<i2").tobytes())


def trim(pcm: np.ndarray, thresh: float = 0.01) -> np.ndarray:
    x = np.abs(pcm.astype(np.float32) / 32768)
    idx = np.where(x > thresh)[0]
    if not len(idx):
        return pcm
    pad = 1600  # 100 ms of margin each side
    return pcm[max(0, idx[0] - pad): idx[-1] + pad]


def build_clips() -> None:
    CLIPS.mkdir(parents=True, exist_ok=True)
    cs = cases()
    ids = ANSWERABLE + DECLINE + BARGE + STT2
    rng = np.random.default_rng(7)
    for voice_key, voice in VOICES.items():
        for cid in ids:
            wav = CLIPS / f"{cid}-{voice_key}.wav"
            if wav.exists():
                continue
            aiff = CLIPS / "_tmp.aiff"
            subprocess.run(["say", "-v", voice, "-o", str(aiff), cs[cid]["question"]], check=True)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), "-ar", "16000", "-ac", "1", str(wav)], check=True)
            write_wav(wav, trim(read_wav(wav)))
    aiff = CLIPS / "_tmp.aiff"
    aiff.unlink(missing_ok=True)
    for cid in ids:  # noisy variant: white noise at 10 dB SNR over the Samantha clip
        out = CLIPS / f"{cid}-noisy.wav"
        x = read_wav(CLIPS / f"{cid}-samantha.wav").astype(np.float32)
        p = np.mean(x ** 2)
        noise = rng.normal(0, np.sqrt(p / 10), len(x))
        write_wav(out, np.clip(x + noise, -32768, 32767))
    print(f"{len(list(CLIPS.glob('*.wav')))} clips in {CLIPS}")


# ---------------------------------------------------------------------------------- WER
def norm_words(t: str) -> List[str]:
    t = t.lower().replace("apex flow", "apexflow").replace("&", " and ")
    t = re.sub(r"(\d),(\d)", r"\1\2", t)
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    return t.split()


def wer(ref: str, hyp: str) -> tuple:
    r, h = norm_words(ref), norm_words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)], len(r)


def run_wer() -> None:
    from rag_system.voice.audio import FRAME_BYTES  # noqa: F401
    from rag_system.voice.providers import FasterWhisperSTT, GroqWhisperSTT

    cs = cases()
    ids = ANSWERABLE + DECLINE
    local = FasterWhisperSTT("local", {"model": "base.en", "compute_type": "int8"}, str(ROOT / "data" / "voice_models"))
    groq = GroqWhisperSTT("groq", {"model": "whisper-large-v3-turbo"}, "")
    local.load()
    out: Dict[str, Any] = {"note": "SYNTHETIC speech (macOS say voices Samantha and Daniel, plus Samantha with 10 dB white noise), "
                                   "16 kHz mono; optimistic compared with recorded human speech", "sets": {}}
    for variant in ("samantha", "daniel", "noisy"):
        row: Dict[str, Any] = {}
        for name, stt in (("local-whisper-base.en", local), ("groq-whisper-large-v3-turbo", groq)):
            errs = words = 0
            lat: List[float] = []
            samples = []
            for cid in ids:
                pcm = (CLIPS / f"{cid}-{variant}.wav")
                tr = stt.transcribe(read_wav(pcm).tobytes())
                e, n = wer(cs[cid]["question"], tr.text)
                errs, words = errs + e, words + n
                lat.append(tr.ms)
                if e:
                    samples.append({"id": cid, "ref": cs[cid]["question"], "hyp": tr.text})
                if name.startswith("groq"):
                    time.sleep(3.2)  # stay under 20 requests/minute
            row[name] = {"wer_pct": round(100 * errs / words, 2), "errors": errs, "ref_words": words,
                         "stt_ms_p50": round(statistics.median(lat)), "stt_ms_p95": round(float(np.percentile(lat, 95))),
                         "clips": len(ids), "mistakes": samples[:8]}
            print(variant, name, row[name]["wer_pct"], "% WER", row[name]["stt_ms_p50"], "ms p50")
        out["sets"][variant] = row
    (RESULTS / "voice-wer.json").write_text(json.dumps(out, indent=2))


# ---------------------------------------------------------------------------------- calls
_last_turn = [0.0]


def pace(min_gap: float = 6.6) -> None:
    """The server's own limits (10 cloud chats and 10 tickets per minute per IP) are left ON, so the benchmark keeps under them."""
    wait = _last_turn[0] + min_gap - time.perf_counter()
    if wait > 0:
        time.sleep(wait)
    _last_turn[0] = time.perf_counter()


class Call:
    def __init__(self, server: str, http=requests):
        self.server = server.rstrip("/")
        for _ in range(6):
            r = http.post(f"{self.server}/api/voice/ticket", timeout=10)
            if r.status_code == 429:
                time.sleep(int(r.headers.get("Retry-After", "8")))
                continue
            break
        t = r.json()["ticket"]
        from simple_websocket import Client

        self.ws = Client.connect(self.server.replace("http", "ws", 1) + f"/ws/voice?ticket={t}")
        self.events: List[tuple] = []  # (perf_counter, kind, payload)
        self.stop = threading.Event()
        self.rx = threading.Thread(target=self._recv, daemon=True)
        self.rx.start()
        self.wait("ready", 10)

    def _recv(self) -> None:
        while not self.stop.is_set():
            try:
                m = self.ws.receive(timeout=0.2)
            except Exception:  # noqa: BLE001
                return
            now = time.perf_counter()
            if m is None:
                continue
            if isinstance(m, bytes):
                self.events.append((now, "audio", struct.unpack(">II", m[:8])))
            else:
                j = json.loads(m)
                self.events.append((now, j["type"], j))

    def send_json(self, msg: dict) -> None:
        self.ws.send(json.dumps(msg))

    def find(self, kind: str, after: float = 0.0):
        return next((e for e in self.events if e[1] == kind and e[0] >= after), None)

    def wait(self, kind: str, timeout: float, after: float = 0.0):
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            e = self.find(kind, after)
            if e:
                return e
            time.sleep(0.005)
        return None

    def stream(self, pcm: np.ndarray, silence_s: float = 0.0, stop_on: str | None = None, hard_s: float = 90.0) -> float:
        """Send audio at real-time pace; returns perf_counter when the last SPEECH frame was sent (end of speech)."""
        data = pcm.astype("<i2").tobytes()
        data += b"\x00" * ((-len(data)) % FRAME)
        t0 = time.perf_counter()
        k = 0
        eos = None
        n_speech = len(data) // FRAME
        deadline = t0 + hard_s
        while time.perf_counter() < deadline:
            if k < n_speech:
                frame = data[k * FRAME:(k + 1) * FRAME]
            else:
                frame = b"\x00" * FRAME
            k += 1
            target = t0 + k * FRAME_S  # a frame holds 32 ms of audio: it is complete (and sent) when that time has elapsed
            wait = target - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            try:
                self.ws.send(frame)
            except Exception:  # noqa: BLE001
                break
            if k == n_speech:
                eos = time.perf_counter()
            if k > n_speech and (k - n_speech) * FRAME_S >= silence_s and stop_on is None:
                break
            if stop_on and self.find(stop_on, eos or 0):
                break
        return eos or time.perf_counter()

    def close(self) -> None:
        self.stop.set()
        try:
            self.ws.close()
        except Exception:  # noqa: BLE001
            pass


def pct(xs: List[float], p: float) -> float | None:
    return round(float(np.percentile(xs, p)), 1) if xs else None


def spoken_numbers_ok(expected: str, answer: str) -> bool:
    from rag_system.engine import _numbers

    strip = lambda s: re.sub(r":00\b", "", s)  # noqa: E731
    need = _numbers(strip(expected)) - {"00"}
    return need <= _numbers(strip(answer))


def run_latency(server: str, name: str, model: str, stt: str | None, private: bool, n: int | None, clipset: str = "main") -> None:
    from eval.checks import is_declining

    cs = cases()
    ids = (STT2 if clipset == "stt2" else ANSWERABLE + DECLINE)[: n or 99]
    rows: List[Dict[str, Any]] = []
    for cid in ids:
        pcm = read_wav(CLIPS / f"{cid}-samantha.wav")
        pace()
        c = Call(server)
        cfg: Dict[str, Any] = {"type": "config", "model": model, "private": private}
        if stt:
            cfg["stt"] = stt
        c.send_json(cfg)
        eos = c.stream(pcm, stop_on="audio")
        first_audio = c.wait("audio", 30, after=eos)
        end = c.wait("turn_end", 90, after=eos)  # audio is paced to real time, so the turn ends when playback would end
        time.sleep(0.2)
        tr = next((e[2]["text"] for e in c.events if e[1] == "transcript"), "")
        spoken = " ".join(e[2]["text"] for e in c.events if e[1] == "sentence")
        m = end[2]["metrics"] if end else {}
        err = next((e[2].get("code") for e in c.events if e[1] == "error"), None)
        e, w = wer(cs[cid]["question"], tr)
        row = {"id": cid, "question": cs[cid]["question"], "transcript": tr, "spoken": spoken, "error": err or m.get("error"),
               "client_eos_to_first_audio_ms": round((first_audio[0] - eos) * 1000, 1) if first_audio else None,
               "server": {k: v for k, v in m.items() if k.endswith("_ms")}, "stt_wer_errors": e, "ref_words": w,
               "should_decline": cs[cid]["should_decline"]}
        if cs[cid]["should_decline"]:
            row["answer_ok"] = is_declining(spoken) and len(spoken) <= 120
        else:
            row["answer_ok"] = spoken_numbers_ok(cs[cid]["expected_answer"], spoken)
        row["spoken_clean"] = not re.search(r"\[doc|document \d|[*#`]|^\s*[-•]", spoken, re.I | re.M)
        row["spoken_words"] = len(spoken.split())
        rows.append(row)
        print(cid, row["client_eos_to_first_audio_ms"], "ms |", "ok" if row["answer_ok"] else "CHECK", "|", spoken[:90])
        c.close()
    ok = [r for r in rows if r["client_eos_to_first_audio_ms"] is not None]
    cl = [r["client_eos_to_first_audio_ms"] for r in ok]

    def col(key: str) -> List[float]:
        return [r["server"][key] for r in ok if r["server"].get(key) is not None]

    summary = {
        "name": name, "model": model, "stt": stt or "local-whisper", "private": private, "turns": len(rows), "with_audio": len(ok),
        "synthetic_speech": True,
        "client_eos_to_first_audio_ms": {"p50": pct(cl, 50), "p95": pct(cl, 95), "min": min(cl) if cl else None, "max": max(cl) if cl else None},
        "breakdown_p50_ms": {k: pct(col(k), 50) for k in ("endpoint_wait_ms", "stt_ms", "to_first_token_ms",
                                                          "first_token_to_first_sentence_ms", "tts_first_chunk_ms",
                                                          "detected_to_first_audio_ms", "eos_to_first_audio_ms")},
        "breakdown_p95_ms": {k: pct(col(k), 95) for k in ("endpoint_wait_ms", "stt_ms", "to_first_token_ms",
                                                          "first_token_to_first_sentence_ms", "tts_first_chunk_ms",
                                                          "detected_to_first_audio_ms", "eos_to_first_audio_ms")},
        "answers_ok": f"{sum(r['answer_ok'] for r in rows)}/{len(rows)}",
        "answers_ok_answerable": f"{sum(r['answer_ok'] for r in rows if not r['should_decline'])}/{sum(1 for r in rows if not r['should_decline'])}",
        "declines_ok": f"{sum(r['answer_ok'] for r in rows if r['should_decline'])}/{sum(1 for r in rows if r['should_decline'])}",
        "spoken_clean": f"{sum(r['spoken_clean'] for r in rows)}/{len(rows)}",
        "spoken_words_p50": statistics.median(r["spoken_words"] for r in rows),
        "errors": [r["error"] for r in rows if r["error"]],
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"voice-latency-{name}.json").write_text(json.dumps({"summary": summary, "turns": rows}, indent=2))
    print(json.dumps(summary, indent=2))


def run_text_baseline(server: str, model: str) -> None:
    """Same 16 questions as typed text through /api/chat, same answer checks, to separate 'voice' from 'model' effects."""
    from eval.checks import is_declining

    cs = cases()
    rows = []
    for cid in ANSWERABLE + DECLINE:
        pace()
        r = requests.post(f"{server}/api/chat", json={"query": cs[cid]["question"], "model": model, "use_cache": False}, timeout=120)
        ans = r.json().get("response") or r.json().get("result", {}).get("response", "")
        ok = (is_declining(ans) and len(ans) <= 120) if cs[cid]["should_decline"] else spoken_numbers_ok(cs[cid]["expected_answer"], ans)
        rows.append({"id": cid, "answer": ans, "answer_ok": ok, "should_decline": cs[cid]["should_decline"], "words": len(ans.split())})
        print(cid, "ok" if ok else "CHECK", ans[:80].replace("\n", " "))
        time.sleep(2)
    out = {"model": model, "answers_ok": f"{sum(r['answer_ok'] for r in rows)}/{len(rows)}",
           "answerable_ok": f"{sum(r['answer_ok'] for r in rows if not r['should_decline'])}/{sum(1 for r in rows if not r['should_decline'])}",
           "declines_ok": f"{sum(r['answer_ok'] for r in rows if r['should_decline'])}/{sum(1 for r in rows if r['should_decline'])}",
           "words_p50": statistics.median(r["words"] for r in rows), "rows": rows}
    (RESULTS / "voice-text-baseline.json").write_text(json.dumps(out, indent=2))
    print({k: v for k, v in out.items() if k != "rows"})


def run_bargein(server: str, model: str) -> None:
    rows = []
    for mode in ("control", "vad"):
        for cid in BARGE[:3]:
            pcm = read_wav(CLIPS / f"{cid}-samantha.wav")
            pace()
            c = Call(server)
            c.send_json({"type": "config", "model": model})
            eos = c.stream(pcm, stop_on="audio")
            fa = c.wait("audio", 60, after=eos)
            if not fa:
                rows.append({"id": cid, "mode": mode, "error": "no audio"})
                c.close()
                continue
            time.sleep(0.3)  # the answer has started playing
            sent_audio_before = sum(1 for e in c.events if e[1] == "audio")
            if mode == "control":
                t_sent = time.perf_counter()
                c.send_json({"type": "barge_in"})
            else:
                interrupt = read_wav(CLIPS / f"c02-samantha.wav") if (CLIPS / "c02-samantha.wav").exists() else pcm
                t_sent = time.perf_counter()  # first voiced frame of the interruption is sent now
                th = threading.Thread(target=lambda: c.stream(interrupt, stop_on=None, silence_s=0.0), daemon=True)
                th.start()
            ack = c.wait("barge_in_ack", 8, after=t_sent)
            end = c.wait("turn_end", 8, after=t_sent)
            time.sleep(0.5)
            last_audio = [e[0] for e in c.events if e[1] == "audio"]
            after_ack = [t for t in last_audio if ack and t > ack[0] + 0.05]
            rows.append({"id": cid, "mode": mode,
                         "to_ack_ms": round((ack[0] - t_sent) * 1000, 1) if ack else None,
                         "to_turn_end_ms": round((end[0] - t_sent) * 1000, 1) if end else None,
                         "server_stop_ms": (end[2]["metrics"].get("barge_in_stop_ms") if end else None),
                         "audio_frames_after_ack_gt_50ms": len(after_ack),
                         "audio_frames_before": sent_audio_before})
            print(rows[-1])
            c.close()
            time.sleep(1.0)
    summary: Dict[str, Any] = {"synthetic_speech": True, "note": "server-side stop only; the browser stops its own playback locally on top of this (not measured)", "rows": rows}
    for mode in ("control", "vad"):
        ms = [r["server_stop_ms"] for r in rows if r["mode"] == mode and r.get("server_stop_ms") is not None]
        ack = [r["to_ack_ms"] for r in rows if r["mode"] == mode and r.get("to_ack_ms") is not None]
        summary[mode] = {"n": len(ms), "server_stop_ms_p50": pct(ms, 50), "server_stop_ms_max": max(ms) if ms else None,
                         "to_ack_ms_p50": pct(ack, 50), "to_ack_ms_max": max(ack) if ack else None}
    (RESULTS / "voice-bargein.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


def run_traces(project: str, host: str) -> None:
    api = lambda path, **p: requests.get(f"{host}/v1/private/{path}", params=p, timeout=20).json()  # noqa: E731
    pid = next(p["id"] for p in api("projects", name=project)["content"] if p["name"] == project)
    traces = api("traces", project_id=pid, size=200)["content"]
    voice = [t for t in traces if t["name"] == "voice_turn"]
    names: Dict[str, int] = {}
    for t in voice[:30]:
        for s in api("spans", project_id=pid, trace_id=t["id"], size=100)["content"]:
            names[s["name"]] = names.get(s["name"], 0) + 1
    out = {"project": project, "traces_total": len(traces), "voice_turn_traces": len(voice),
           "chat_traces": sum(t["name"] == "chat" for t in traces), "voice_span_names_over_first_30": names}
    (RESULTS / "voice-traces.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["clips", "wer", "latency", "bargein", "traces", "text"])
    ap.add_argument("--server", default="http://127.0.0.1:5055")
    ap.add_argument("--name", default="cloud")
    ap.add_argument("--model", default="groq-gpt-oss")
    ap.add_argument("--stt", default=None)
    ap.add_argument("--private", action="store_true")
    ap.add_argument("-n", type=int, default=None)
    ap.add_argument("--clipset", default="main", choices=["main", "stt2"])
    ap.add_argument("--project", default="apexflow-live")
    ap.add_argument("--opik", default=os.environ.get("OPIK_URL", "http://localhost:5173/api"))
    a = ap.parse_args()
    if a.cmd == "clips":
        build_clips()
    elif a.cmd == "wer":
        run_wer()
    elif a.cmd == "latency":
        run_latency(a.server, a.name, a.model, a.stt, a.private, a.n, a.clipset)
    elif a.cmd == "text":
        run_text_baseline(a.server, a.model)
    elif a.cmd == "bargein":
        run_bargein(a.server, a.model)
    else:
        run_traces(a.project, a.opik)
