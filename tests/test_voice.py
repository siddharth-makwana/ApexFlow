import json
import threading
import time

import numpy as np
import pytest

from rag_system import tracing
from rag_system.config import AppSettings
from rag_system.limits.service import QuotaExceeded, Verdict
from rag_system.voice.audio import FRAME_BYTES, float_to_pcm
from rag_system.voice.providers import SpeechError, Transcript
from rag_system.voice.session import HEADER, VoiceSession
from rag_system.voice.text import SentenceSplitter, speakable
from rag_system.voice.ticket import TicketError, VoiceTickets
from rag_system.voice.vad import FRAME_MS, Endpointer
from tests.test_tracing import FakeClient


# ------------------------------------------------------------------ sentence splitting
def split_all(text, step=7):
    s, out = SentenceSplitter(), []
    for i in range(0, len(text), step):  # arrives a few characters at a time, like model tokens
        out += s.feed(text[i:i + step])
    return out + s.flush()


@pytest.mark.parametrize("text,expected", [
    ("Tier 2 answers in 6 hours. Tier 3 answers in 2 hours.", ["Tier 2 answers in 6 hours.", "Tier 3 answers in 2 hours."]),
    ("Core hours are 10:00 a.m. to 3:00 p.m. Eastern. Please plan around them.",
     ["Core hours are 10:00 a.m. to 3:00 p.m. Eastern.", "Please plan around them."]),
    ("The Pro plan costs $150.00 per seat. Billing is monthly.", ["The Pro plan costs $150.00 per seat.", "Billing is monthly."]),
    ("Yes. Tier 2 responds within 6 hours.", ["Yes. Tier 2 responds within 6 hours."]),  # too short to stand alone
    ("Contact Dr. Lee for refunds, e.g. Slack works. Thanks for asking.",
     ["Contact Dr. Lee for refunds, e.g. Slack works.", "Thanks for asking."]),
    ("Is it covered? It is covered for 30 days!", ["Is it covered?", "It is covered for 30 days!"]),
    ("Version 2.5 ships in March. Version 3.0 follows.", ["Version 2.5 ships in March.", "Version 3.0 follows."]),
])
def test_sentence_splitter_survives_times_money_abbreviations(text, expected):
    assert split_all(text) == expected
    assert split_all(text, step=1000) == expected


def test_a_long_run_without_punctuation_is_cut_so_audio_can_start():
    out = split_all("word " * 120)
    assert len(out) >= 2 and all(len(x) <= 300 for x in out)


def test_speakable_removes_citations_markdown_and_bullets():
    assert speakable("**Tier 2** answers in 6 hours [Document 1].") == "Tier 2 answers in 6 hours."
    assert speakable("- see [the policy](http://x.y/z) for `details` [Document 2, 3]") == "see the policy for details"
    assert speakable("1. First step\n2. Second step") == "First step Second step"


# ------------------------------------------------------------------ endpointing
def frames(voiced, n):
    return [(b"\x01\x00" * (FRAME_BYTES // 2) if voiced else b"\x00" * FRAME_BYTES, voiced) for _ in range(n)]


def run_endpointer(pattern, **kw):
    voiced_by_frame = {}

    def prob(frame):
        return 0.9 if frame[:2] == b"\x01\x00" else 0.0

    ep = Endpointer(prob, **kw)
    events, now = [], 100.0
    for voiced, n in pattern:
        for f, _ in frames(voiced, n):
            now += FRAME_MS / 1000
            events += [(k, p, now) for k, p in ep.feed(f, now)]
    return events


def test_endpointer_finds_one_utterance_after_the_configured_silence():
    ev = run_endpointer([(False, 10), (True, 30), (False, 30)], end_silence_ms=600)
    kinds = [e[0] for e in ev]
    assert kinds == ["speech_start", "utterance"]
    utt = ev[1][1]
    assert 0.9 < utt.speech_ms / 1000 < 1.1 and 550 <= utt.end_silence_ms <= 650
    assert utt.last_voiced_at < ev[1][2]


def test_endpointer_ignores_a_click_and_keeps_a_short_pause_inside_one_utterance():
    assert run_endpointer([(True, 2), (False, 30)]) == []
    ev = run_endpointer([(True, 15), (False, 8), (True, 15), (False, 30)], end_silence_ms=600)
    assert [e[0] for e in ev] == ["speech_start", "utterance"]  # 256 ms pause < 600 ms: still one utterance


def test_endpointer_cuts_an_endless_utterance():
    ev = run_endpointer([(True, 400)], max_utterance_s=3.0)
    assert [e[0] for e in ev][:2] == ["speech_start", "utterance"]


# ------------------------------------------------------------------ tickets
def test_a_ticket_works_once_and_expires():
    now = [1000.0]
    t = VoiceTickets("s" * 40, ttl_seconds=30, clock=lambda: now[0])
    tok = t.issue("u1")
    assert t.redeem(tok) == "u1"
    with pytest.raises(TicketError):
        t.redeem(tok)  # second use
    with pytest.raises(TicketError):
        t.redeem("garbage")
    assert VoiceTickets("other" * 10, 30).issue("x") != tok
    with pytest.raises(TicketError):
        VoiceTickets("t" * 40, 30).redeem(tok)  # signed with a different secret


def test_an_expired_ticket_is_refused():
    t = VoiceTickets("s" * 40, ttl_seconds=0)
    tok = t.issue("u1")
    time.sleep(1.1)
    with pytest.raises(TicketError):
        t.redeem(tok)


# ------------------------------------------------------------------ the session, with fakes
class FakeSTT:
    local, name = True, "fake-stt"

    def __init__(self, text="what is the SLA for tier two", delay=0.0):
        self.text, self.delay, self.calls = text, delay, 0

    def transcribe(self, pcm):
        self.calls += 1
        time.sleep(self.delay)
        return Transcript(self.text, self.delay * 1000, self.name)


class FakeTTS:
    sample_rate = 22050

    def __init__(self):
        self.spoken = []

    def synthesize(self, text):
        self.spoken.append(text)
        for _ in range(3):
            time.sleep(0.01)
            yield b"\x01\x00" * 2000


class FakeRegistry:
    stt_default = "fake-stt"

    def __init__(self, stt=None):
        self.stt = {"fake-stt": stt or FakeSTT()}
        self.tts = FakeTTS()

    def pick_stt(self, name, private):
        if name and name not in self.stt:
            raise SpeechError("unknown")
        return self.stt[name or self.stt_default]

    def pick_tts(self, name=None):
        return self.tts

    def preload(self):
        pass


class FakeChat:
    def __init__(self, tokens, gap=0.0, evidence="Tier 2 answers in 6 hours.", n_docs=1):
        self.tokens, self.gap, self.evidence, self.n_docs = tokens, gap, evidence, n_docs
        self.closed = threading.Event()
        self.calls = []

    def is_cloud(self, model, private):
        return False

    def stream_chat(self, query, strategy, session_id, model, private, user_id, voice=False):
        self.calls.append({"query": query, "voice": voice})
        return self._gen()

    def _gen(self):
        try:
            yield "sources", {"sources": [], "_evidence": self.evidence, "_n_docs": self.n_docs}
            for t in self.tokens:
                time.sleep(self.gap)
                yield "token", {"text": t}
            yield "done", {"final_text": "".join(self.tokens), "metadata": {}}
        finally:
            self.closed.set()


def make_session(chat, registry=None, tracer=None, limits=None, **kw):
    out = {"json": [], "audio": []}
    s = AppSettings(_env_file=None, voice_enabled=True, voice_end_silence_ms=300)
    sess = VoiceSession(chat=chat, registry=registry or FakeRegistry(), settings=s, limits=limits, tracer=tracer,
                        send_json=out["json"].append, send_audio=out["audio"].append,
                        prob_fn=lambda f: 0.9 if f[:2] == b"\x01\x00" else 0.0, **kw)
    return sess, out


def speak(sess, seconds=1.0, silence=0.6):
    for f, _ in frames(True, int(seconds * 1000 / FRAME_MS)):
        sess.on_audio(f)
    for f, _ in frames(False, int(silence * 1000 / FRAME_MS)):
        sess.on_audio(f)


def kinds(out):
    return [m["type"] for m in out["json"]]


def test_a_spoken_question_gets_a_spoken_answer_in_order():
    chat = FakeChat(["Tier 2 answers in 6 hours [Document 1]. ", "Tier 3 answers in 2 hours."], evidence="Tier 2 answers in 6 hours. Tier 3 answers in 2 hours.")
    sess, out = make_session(chat)
    sess.start()
    speak(sess)
    sess.join(10)
    assert kinds(out)[0] == "ready" and "speech_start" in kinds(out) and "transcript" in kinds(out)
    assert [m["text"] for m in out["json"] if m["type"] == "sentence"] == [
        "Tier 2 answers in 6 hours.", "Tier 3 answers in 2 hours."]  # citation tag never reaches the voice
    assert sess.registry.tts.spoken == ["Tier 2 answers in 6 hours.", "Tier 3 answers in 2 hours."]
    turn, idx = HEADER.unpack(out["audio"][0][:8])
    assert turn == 1 and idx == 0
    assert [HEADER.unpack(a[:8])[1] for a in out["audio"]] == sorted(HEADER.unpack(a[:8])[1] for a in out["audio"])
    assert chat.calls == [{"query": "what is the SLA for tier two", "voice": True}]
    end = out["json"][-1]
    assert end["type"] == "turn_end" and end["metrics"]["eos_to_first_audio_ms"] > 0 and not end["cancelled"]
    assert end["metrics"]["endpoint_wait_ms"] is not None  # real pacing is measured by the harness, tests feed instantly


def test_numbers_the_evidence_does_not_support_are_not_spoken():
    chat = FakeChat(["The SLA is 99 hours for Tier 2. Tier 3 is 2 hours."], evidence="Tier 3 answers in 2 hours.")
    sess, out = make_session(chat)
    sess.start()
    speak(sess)
    sess.join(10)
    spoken = " ".join(sess.registry.tts.spoken)
    assert "99" not in spoken and "2 hours" in spoken


def test_if_every_sentence_is_unsupported_the_voice_declines():
    chat = FakeChat(["The SLA is 99 hours for Tier 7."], evidence="Tier 2 answers in 6 hours.")
    sess, out = make_session(chat)
    sess.start()
    speak(sess)
    sess.join(10)
    assert sess.registry.tts.spoken == ["I don't have that information in the provided documents."]


def test_barge_in_stops_audio_and_closes_the_model_stream():
    chat = FakeChat([f"Sentence number {i} is a fairly long sentence. " for i in range(40)], gap=0.02)
    sess, out = make_session(chat)
    sess.start()
    speak(sess)
    deadline = time.time() + 5
    while not out["audio"] and time.time() < deadline:
        time.sleep(0.01)
    assert out["audio"], "answer never started"
    t0 = time.perf_counter()
    sess.on_control({"type": "barge_in"})
    sess.join(5)
    stop_ms = (time.perf_counter() - t0) * 1000
    sent_at_cancel = len(out["audio"])
    time.sleep(0.2)
    assert len(out["audio"]) == sent_at_cancel  # nothing leaves after the cancel
    assert chat.closed.is_set(), "the model stream must be closed so generation stops"
    end = [m for m in out["json"] if m["type"] == "turn_end"][-1]
    assert end["cancelled"] and end["metrics"]["barge_in_stop_ms"] is not None and stop_ms < 1500
    assert any(m["type"] == "barge_in_ack" for m in out["json"])


def test_speaking_over_the_answer_cancels_it_and_starts_the_next_turn():
    chat = FakeChat([f"Sentence number {i} is a fairly long sentence. " for i in range(40)], gap=0.02)
    reg = FakeRegistry()
    sess, out = make_session(chat, reg)
    sess.start()
    speak(sess, silence=0.5)
    time.sleep(0.3)
    speak(sess, seconds=0.6, silence=0.5)  # the user talks again while the answer plays
    sess.join(10)
    assert sum(1 for m in out["json"] if m["type"] == "barge_in_ack") >= 1
    assert len(chat.calls) == 2


def test_a_cloud_stt_is_refused_in_private_mode():
    reg = FakeRegistry()
    sess, out = make_session(FakeChat(["x"]), reg)
    reg.pick_stt = lambda name, private: (_ for _ in ()).throw(SpeechError("Private mode: cloud speech-to-text is not allowed")) if private else FakeSTT()
    sess.on_control({"type": "config", "private": True, "stt": "groq-whisper"})
    assert any(m.get("code") == "bad_config" for m in out["json"])


def test_quota_exhaustion_is_spoken_politely_and_nothing_crashes():
    class Chat(FakeChat):
        def stream_chat(self, *a, **k):
            raise QuotaExceeded(Verdict(False, 60, "daily_global", "free budget used"))

    sess, out = make_session(Chat([]))
    sess.start()
    speak(sess)
    sess.join(10)
    assert any(m.get("code") == "quota" for m in out["json"])
    assert any("free limit" in t for t in sess.registry.tts.spoken)


def test_silence_or_a_hallucinated_transcript_does_not_reach_the_model():
    chat = FakeChat(["x"])
    sess, out = make_session(chat, FakeRegistry(FakeSTT(text="you")))
    sess.start()
    speak(sess, seconds=0.5)
    sess.join(10)
    assert chat.calls == []


def test_the_call_is_cut_after_the_time_limit_and_oversized_frames_are_refused():
    t = [1000.0]
    sess, out = make_session(FakeChat(["x"]), clock=lambda: t[0])
    sess.on_audio(b"\x00" * (sess.s.voice_max_frame_bytes + 1))
    assert sess.closed and any(m.get("code") == "frame_too_large" for m in out["json"])
    sess2, out2 = make_session(FakeChat(["x"]), clock=lambda: t[0])
    t[0] += sess2.s.voice_max_call_seconds + 1
    sess2.on_audio(b"\x00" * 100)
    assert sess2.closed and any(m.get("code") == "call_too_long" for m in out2["json"])


def test_a_voice_turn_is_one_trace_with_a_span_per_step():
    client = FakeClient()
    tracer = tracing.Tracer(enabled=True, client_factory=lambda: client)
    chat = FakeChat(["Tier 2 answers in 6 hours [Document 1]. ", "Tier 3 answers in 2 hours."], gap=0.01,
                    evidence="Tier 2 answers in 6 hours. Tier 3 answers in 2 hours.")
    sess, out = make_session(chat, tracer=tracer)
    sess.start()
    speak(sess)
    sess.join(10)
    tracer.flush()
    assert len(client.traces) == 1
    t = client.traces[0]
    assert t["name"] == "voice_turn" and t["input"] == {"transcript": "what is the SLA for tier two"}
    names = [s["name"] for s in client.spans]
    assert {"vad", "stt", "rag", "first_token", "tts_first_chunk"} <= set(names)
    assert all(s["trace_id"] == t["id"] for s in client.spans)
    assert "audio" not in json.dumps(t, default=str).lower().replace("audio_ms", "")
    assert t["metadata"]["latency"]["eos_to_first_audio_ms"] > 0


# ------------------------------------------------------------------ the real WebSocket route
@pytest.fixture()
def voice_server():
    from werkzeug.serving import make_server

    from rag_system.api.factory import create_app

    chat = FakeChat(["Tier 2 answers in 6 hours [Document 1]. ", "Tier 3 answers in 2 hours."],
                    evidence="Tier 2 answers in 6 hours. Tier 3 answers in 2 hours.")
    chat.tracer = tracing.Tracer(enabled=False)
    settings = AppSettings(_env_file=None, voice_enabled=True, voice_end_silence_ms=300, voice_max_concurrent_calls=1,
                           backend_enabled=False, enable_rate_limit=False)
    app, _ = create_app(settings, chat_service=chat, voice_registry=FakeRegistry(),
                        voice_vad=lambda: (lambda f: 0.9 if f[:2] == b"\x01\x00" else 0.0))
    srv = make_server("127.0.0.1", 0, app, threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield app, f"127.0.0.1:{srv.server_port}"
    srv.shutdown()


def _ticket(app):
    r = app.test_client().post("/api/voice/ticket")
    assert r.status_code == 200
    return r.get_json()["ticket"]


def _connect(host, ticket, origin=None):
    from simple_websocket import Client

    return Client.connect(f"ws://{host}/ws/voice?ticket={ticket}", headers={"Origin": origin} if origin else None)


def _recv_json(c, timeout=5):
    while True:
        m = c.receive(timeout=timeout)
        if isinstance(m, str):
            return json.loads(m)


def test_websocket_rejects_a_bad_reused_or_foreign_origin_ticket(voice_server):
    from simple_websocket import ConnectionClosed

    app, host = voice_server

    def refused(c):
        try:
            return _recv_json(c)["code"]
        except ConnectionClosed:
            return "closed"

    assert refused(_connect(host, "nonsense")) == "bad_ticket"
    t = _ticket(app)
    c = _connect(host, t)
    assert _recv_json(c)["type"] == "ready"
    c.close()
    assert refused(_connect(host, t)) == "bad_ticket"  # used once
    assert refused(_connect(host, _ticket(app), origin="https://evil.example")) == "origin_not_allowed"


def test_websocket_call_end_to_end_and_concurrency_cap(voice_server):
    app, host = voice_server
    c = _connect(host, _ticket(app))
    assert _recv_json(c)["type"] == "ready"
    second = _connect(host, _ticket(app))
    assert _recv_json(second)["code"] == "busy"  # cap is 1 call
    for f, _ in frames(True, 30) + frames(False, 20):
        c.send(f)
    audio, types = 0, []
    deadline = time.time() + 10
    while time.time() < deadline:
        m = c.receive(timeout=2)
        if isinstance(m, bytes):
            audio += 1
        elif m:
            types.append(json.loads(m)["type"])
            if types[-1] == "turn_end":
                break
    assert audio >= 2 and "transcript" in types and "sentence" in types and types[-1] == "turn_end"
    c.close()


def test_audio_is_sent_no_further_ahead_of_playback_than_the_lead_so_barge_in_has_something_to_cancel():
    class LongTTS(FakeTTS):
        def synthesize(self, text):
            self.spoken.append(text)
            for _ in range(20):  # 20 x 8192 bytes at 22.05 kHz = 3.7 s of speech, produced instantly
                yield b"\x01\x00" * 4096

    reg = FakeRegistry()
    reg.tts = LongTTS()
    chat = FakeChat(["This is one long answer that needs several seconds of speech to read out loud."])
    out = {"json": [], "audio": []}
    s = AppSettings(_env_file=None, voice_enabled=True, voice_end_silence_ms=300, voice_lead_seconds=0.3)
    sess = VoiceSession(chat=chat, registry=reg, settings=s, send_json=out["json"].append, send_audio=out["audio"].append,
                        prob_fn=lambda f: 0.9 if f[:2] == b"\x01\x00" else 0.0)
    sess.start()
    speak(sess)
    time.sleep(0.9)
    sent = len(out["audio"])
    assert 0 < sent <= 8, f"{sent} frames (~0.19 s each) went out in under a second: the lead is not holding"
    sess.on_control({"type": "barge_in"})
    sess.join(5)
    assert len(out["audio"]) <= sent + 1
    assert [m for m in out["json"] if m["type"] == "turn_end"][-1]["cancelled"]
