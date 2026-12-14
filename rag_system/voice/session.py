"""One voice call. Transport-agnostic: the WebSocket route feeds `on_audio` / `on_control` and passes send callbacks, so the
whole pipeline is testable without a socket.

Wire protocol (one WebSocket per call)
  client -> server  binary: 16 kHz mono 16-bit little-endian PCM, any chunk size (buffered into 32 ms frames)
                    text:   {"type":"barge_in"} (the user started talking over the answer: stop now)
                            {"type":"config","stt":"local-whisper|groq-whisper","private":bool,"strategy":"hybrid|base|bm25|..."}  (only before the first audio)
                            {"type":"end"}
  server -> client  text:   ready, speech_start, thinking, transcript, sentence, turn_end (with latency marks), barge_in_ack, error
                    binary: 8-byte header (turn id uint32, sentence index uint32, big endian) + 16-bit mono PCM at `tts_rate`
Every audio frame carries its turn id so the client can drop frames of an answer it already cancelled.
"""
from __future__ import annotations

import queue
import struct
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from loguru import logger

from rag_system import tracing
from rag_system.engine import NO_ANSWER_TEXT, drop_ungrounded_numbers, sanitize_citations
from rag_system.limits.service import QuotaExceeded
from rag_system.voice.audio import FRAME_BYTES
from rag_system.voice.providers import SpeechError
from rag_system.voice.text import SentenceSplitter, speakable
from rag_system.voice.vad import Endpointer

HEADER = struct.Struct(">II")
OUT_FRAME_BYTES = 8192
HALLUCINATIONS = {"you", "thank you.", "thank you", "thanks for watching!", "bye.", "."}
SORRY = {"quota": "I've hit my free limit for now. Please try again a little later.",
         "error": "Sorry, I couldn't answer that just now.",
         "heard_nothing": "Sorry, I didn't catch that."}


class VoiceSession:
    def __init__(self, *, chat, registry, settings, limits=None, tracer=None, user_id: Optional[str] = None, ip: str = "",
                 send_json: Callable[[dict], None], send_audio: Callable[[bytes], None],
                 prob_fn: Callable[[bytes], float], clock: Callable[[], float] = time.time, model: Optional[str] = None,
                 session_id: Optional[str] = None):
        self.chat, self.registry, self.s, self.limits = chat, registry, settings, limits
        self.tracer = tracer or tracing.Tracer(enabled=False)
        self.user_id, self.ip, self.model, self.session_id = user_id, ip, model, session_id
        self._send_json, self._send_audio, self.clock = send_json, send_audio, clock
        self.private = False
        self.strategy = "hybrid"  # retrieval strategy for spoken questions; the call panel can switch it
        self.stt_name: Optional[str] = None
        self.endpointer = Endpointer(prob_fn, end_silence_ms=settings.voice_end_silence_ms,
                                     max_utterance_s=settings.voice_max_utterance_seconds)
        self._buf = bytearray()
        self._send_lock = threading.Lock()
        self._turn_id = 0
        self._cancel = threading.Event()
        self._turn_thread: Optional[threading.Thread] = None
        self._speaking = False
        self._cancel_marks: Dict[int, float] = {}
        self.started_at = clock()
        self.turns = 0
        self.closed = False
        self.audio_received_bytes = 0
        self.turn_metrics: List[dict] = []

    # ---------------------------------------------------------------- transport side
    def start(self) -> None:
        tts = self.registry.pick_tts()
        self._json({"type": "ready", "rate_in": 16000, "tts_rate": getattr(tts, "sample_rate", 22050),
                    "end_silence_ms": self.s.voice_end_silence_ms, "max_call_seconds": self.s.voice_max_call_seconds,
                    "stt": self.registry.stt_default})

    def on_audio(self, data: bytes) -> None:
        if self.closed:
            return
        if len(data) > self.s.voice_max_frame_bytes:
            self._json({"type": "error", "code": "frame_too_large"})
            self.close()
            return
        if self.clock() - self.started_at > self.s.voice_max_call_seconds:
            self._json({"type": "error", "code": "call_too_long"})
            self.close()
            return
        self.audio_received_bytes += len(data)
        self._buf += data
        while len(self._buf) >= FRAME_BYTES:
            frame = bytes(self._buf[:FRAME_BYTES])
            del self._buf[:FRAME_BYTES]
            for kind, payload in self.endpointer.feed(frame, self.clock()):
                if kind == "speech_start":
                    self._json({"type": "speech_start"})
                    if self._turn_active():
                        self.barge_in("vad")
                elif kind == "utterance":
                    self._begin_turn(payload)

    def on_control(self, msg: Dict[str, Any]) -> None:
        kind = msg.get("type")
        if kind == "barge_in":
            self.barge_in("client")
        elif kind == "config" and self.audio_received_bytes == 0:
            self.private = bool(msg.get("private", False))
            if isinstance(msg.get("strategy"), str):
                self.strategy = msg["strategy"][:32]  # unknown values fall back to the default inside ChatService
            if isinstance(msg.get("model"), str):
                self.model = msg["model"][:64]  # validated against the registry when the turn runs
            name = msg.get("stt")
            if name:
                try:
                    self.registry.pick_stt(name, self.private)
                    self.stt_name = name
                except SpeechError as exc:
                    self._json({"type": "error", "code": "bad_config", "message": str(exc)})
            elif self.private:
                self.stt_name = None
        elif kind == "end":
            self.close()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._cancel.set()

    def join(self, timeout: float = 30.0) -> None:
        t = self._turn_thread
        if t is not None:
            t.join(timeout)

    # ---------------------------------------------------------------- barge-in
    def _turn_active(self) -> bool:
        t = self._turn_thread
        return bool(t and t.is_alive() and not self._cancel.is_set())

    def barge_in(self, source: str) -> None:
        if not self._turn_active():
            return
        self._cancel_marks[self._turn_id] = self.clock()
        self._cancel.set()
        self._json({"type": "barge_in_ack", "turn": self._turn_id, "source": source})

    # ---------------------------------------------------------------- one turn
    def _begin_turn(self, utt) -> None:
        if self.turns >= self.s.voice_max_turns_per_call:
            self._json({"type": "error", "code": "too_many_turns"})
            self.close()
            return
        prev = self._turn_thread
        if prev is not None and prev.is_alive():
            self._cancel.set()
        self.turns += 1
        self._turn_id += 1
        cancel = threading.Event()
        self._cancel = cancel
        t = threading.Thread(target=self._run_turn, args=(self._turn_id, utt, cancel, prev, self.clock()), daemon=True,
                             name=f"voice-turn-{self._turn_id}")
        self._turn_thread = t
        t.start()

    def _json(self, msg: dict) -> None:
        try:
            with self._send_lock:
                self._send_json(msg)
        except Exception:  # noqa: BLE001 - peer gone
            self.closed = True

    def _audio(self, turn: int, idx: int, pcm: bytes, cancel: threading.Event) -> bool:
        """Send one audio frame unless the turn was cancelled. Checked under the lock so nothing leaves after cancel."""
        try:
            with self._send_lock:
                if cancel.is_set():
                    return False
                self._send_audio(HEADER.pack(turn, idx) + pcm)
            return True
        except Exception:  # noqa: BLE001
            self.closed = True
            return False

    def _run_turn(self, turn: int, utt, cancel: threading.Event, prev, detected_at: float) -> None:
        if prev is not None:
            prev.join(5)
        clock = self.clock
        marks: Dict[str, float] = {"end_of_speech": utt.last_voiced_at, "endpoint_detected": detected_at}
        spans: List[tuple] = []  # (name, start, end, extra)
        builder = self.tracer.builder("voice_turn", start=utt.first_voiced_at,
                                      tags=["voice", f"turn:{turn}"], thread_id=self.session_id,
                                      metadata={"turn": turn, "speech_ms": round(utt.speech_ms),
                                                "endpoint_silence_ms": round(utt.end_silence_ms), "private": self.private})
        rag_span = tracing.new_id()
        token = tracing.external.set((builder, rag_span))
        error: Optional[str] = None
        answer_parts: List[str] = []
        transcript = ""
        cancelled_at = None
        try:
            builder.span("vad", utt.first_voiced_at, detected_at, input={"speech_ms": round(utt.speech_ms)},
                         output={"end_silence_ms": round(utt.end_silence_ms)})
            self._json({"type": "thinking", "turn": turn})
            # ---- speech to text
            try:
                stt = self.registry.pick_stt(self.stt_name, self.private)
            except SpeechError as exc:
                raise _Fail("bad_config", str(exc)) from exc
            if not stt.local and self.limits is not None:
                verdict = self.limits.spend_cloud(self.user_id)
                if not verdict.allowed:
                    raise _Fail("quota", "cloud speech budget used up")
            t0 = clock()
            try:
                tr = stt.transcribe(utt.pcm)
            except SpeechError as exc:
                raise _Fail("stt", str(exc)) from exc
            marks["stt_start"], marks["stt_end"] = t0, clock()
            transcript = tr.text
            builder.span("stt", t0, marks["stt_end"], type="general", input={"audio_ms": round(len(utt.pcm) / 32)},
                         output={"transcript": transcript, "provider": tr.provider}, metadata={"local": stt.local})
            if cancel.is_set():
                cancelled_at = clock()
                return
            clean = transcript.strip()
            if len(clean) < 2 or (utt.speech_ms < 700 and clean.lower() in HALLUCINATIONS):
                self._json({"type": "transcript", "turn": turn, "text": "", "final": True})
                self._speak_text(turn, SORRY["heard_nothing"], cancel, marks)
                return
            self._json({"type": "transcript", "turn": turn, "text": clean, "final": True})
            builder.input = {"transcript": clean}
            # ---- retrieval-augmented answer, spoken sentence by sentence
            if self.limits is not None:
                cloud = self.chat.is_cloud(self.model, self.private)
                verdict = self.limits.check_rate(self.user_id, self.ip, cloud)
                if not verdict.allowed:
                    raise _Fail("rate", verdict.message or "rate limited")
            marks["rag_start"] = clock()
            try:
                events = self.chat.stream_chat(clean, self.strategy, self.session_id, self.model, self.private, self.user_id,
                                               voice=True)
            except QuotaExceeded as exc:
                raise _Fail("quota", exc.verdict.message) from exc
            except ValueError as exc:
                raise _Fail("bad_request", str(exc)) from exc
            try:
                self._speak_events(turn, events, cancel, marks, answer_parts)
            finally:
                events.close()
            marks["rag_end"] = clock()
            if cancel.is_set():
                cancelled_at = self._cancel_marks.get(turn) and clock()
        except _Fail as f:
            error = f.code
            logger.info("voice turn failed: {} ({})", f.code, f.detail)
            self._json({"type": "error", "code": f.code, "turn": turn, "message": f.detail[:200]})
            if not cancel.is_set():
                self._speak_text(turn, SORRY["quota" if f.code in ("quota", "rate") else "error"], cancel, marks)
        except Exception as exc:  # noqa: BLE001
            error = "internal"
            logger.exception("voice turn crashed")
            self._json({"type": "error", "code": "internal", "turn": turn})
        finally:
            tracing.external.reset(token)
            self._finish_turn(turn, cancel, marks, builder, rag_span, transcript, "".join(answer_parts), error, cancelled_at)

    # -- speaking ---------------------------------------------------------
    def _speak_events(self, turn, events, cancel, marks, answer_parts) -> None:
        splitter = SentenceSplitter()
        evidence, n_docs = None, None
        idx = 0
        for event, data in events:
            if cancel.is_set():
                return
            if event == "sources":
                evidence, n_docs = data.get("_evidence"), data.get("_n_docs")
            elif event == "token":
                marks.setdefault("first_token", self.clock())
                for sentence in splitter.feed(data["text"]):
                    idx = self._speak_sentence(turn, idx, sentence, evidence, n_docs, cancel, marks, answer_parts)
                    if cancel.is_set():
                        return
            elif event == "done":
                marks.setdefault("first_token", self.clock())
                for sentence in splitter.flush():
                    idx = self._speak_sentence(turn, idx, sentence, evidence, n_docs, cancel, marks, answer_parts)
                if idx == 0 and marks.get("dropped") and not cancel.is_set():
                    answer_parts.append(NO_ANSWER_TEXT)
                    self._speak_text(turn, NO_ANSWER_TEXT, cancel, marks)  # everything said was unsupported
            elif event == "error":
                raise _Fail("error", str(data.get("message", ""))[:200])

    def _speak_sentence(self, turn, idx, sentence, evidence, n_docs, cancel, marks, answer_parts) -> int:
        """Per-sentence checks that the whole-answer finalizer would otherwise apply only after the audio is gone."""
        marks.setdefault("first_sentence", self.clock())
        text = sentence
        if n_docs is not None:
            text = sanitize_citations(text, n_docs)
        if evidence:
            checked = drop_ungrounded_numbers(text, evidence)
            if checked == NO_ANSWER_TEXT and NO_ANSWER_TEXT.lower().rstrip(".") not in text.lower():
                marks["dropped"] = marks.get("dropped", 0) + 1  # an invented figure: leave this sentence out of the audio
                return idx
            text = checked
        text = speakable(text)
        if not text:
            return idx
        answer_parts.append(text)
        self._json({"type": "sentence", "turn": turn, "index": idx, "text": text})
        self._synthesize(turn, idx, text, cancel, marks)
        return idx + 1

    def _speak_text(self, turn, text, cancel, marks) -> None:
        self._json({"type": "sentence", "turn": turn, "index": 0, "text": text})
        self._synthesize(turn, 0, text, cancel, marks)

    def _synthesize(self, turn, idx, text, cancel, marks) -> None:
        tts = self.registry.pick_tts()
        t0 = self.clock()
        try:
            rate = getattr(tts, "sample_rate", 22050)
            for chunk in tts.synthesize(text):
                for i in range(0, len(chunk), OUT_FRAME_BYTES):
                    piece = chunk[i:i + OUT_FRAME_BYTES]
                    if "audio_t0" in marks:  # keep at most `lead` seconds of audio ahead of what the listener has heard
                        while True:
                            ahead = marks["audio_sent_s"] - (time.monotonic() - marks["audio_t0"])
                            if ahead <= self.s.voice_lead_seconds:
                                break
                            if cancel.wait(min(ahead - self.s.voice_lead_seconds, 0.25)):
                                return
                    if cancel.is_set():
                        return
                    ok = self._audio(turn, idx, piece, cancel)
                    if not ok:
                        return
                    if "first_audio" not in marks:
                        marks["first_audio"] = self.clock()
                        marks["tts_first_start"] = t0
                        marks["audio_t0"] = time.monotonic()
                        marks["audio_sent_s"] = 0.0
                    marks["audio_sent_s"] += len(piece) / 2 / rate
        except SpeechError as exc:
            raise _Fail("tts", str(exc)) from exc

    # -- bookkeeping ------------------------------------------------------
    def _finish_turn(self, turn, cancel, marks, builder, rag_span, transcript, answer, error, cancelled_at) -> None:
        now = self.clock()
        eos = marks["end_of_speech"]
        ms = lambda a, b: round((marks[b] - marks[a]) * 1000, 1) if a in marks and b in marks else None  # noqa: E731
        stop_ms = None
        if turn in self._cancel_marks:
            stop_ms = round((now - self._cancel_marks[turn]) * 1000, 1)  # barge-in received -> turn fully stopped
        m = {"turn": turn, "cancelled": cancel.is_set() and turn in self._cancel_marks, "error": error,
             "endpoint_wait_ms": ms("end_of_speech", "endpoint_detected"),
             "stt_ms": ms("stt_start", "stt_end"),
             "to_first_token_ms": ms("rag_start", "first_token"),
             "first_token_to_first_sentence_ms": ms("first_token", "first_sentence"),
             "tts_first_chunk_ms": ms("tts_first_start", "first_audio"),
             "eos_to_first_audio_ms": ms("end_of_speech", "first_audio"),
             "detected_to_first_audio_ms": ms("endpoint_detected", "first_audio"),
             "barge_in_stop_ms": stop_ms}
        self.turn_metrics.append(m)
        rs = marks.get("rag_start")
        if rs is not None:
            builder.span("rag", rs, marks.get("rag_end", now), span_id=rag_span,
                         input={"query": transcript}, output={"answer": answer})
            if "first_token" in marks:
                builder.span("first_token", rs, marks["first_token"], output={"ms": m["to_first_token_ms"]})
        if "first_audio" in marks and "tts_first_start" in marks:
            builder.span("tts_first_chunk", marks["tts_first_start"], marks["first_audio"],
                         output={"ms": m["tts_first_chunk_ms"]})
        if turn in self._cancel_marks:
            builder.span("barge_in", self._cancel_marks[turn], now, output={"stop_ms": stop_ms})
        builder.metadata.update({"latency": {k: v for k, v in m.items() if v is not None}})
        builder.finish({"transcript": transcript, "answer": answer}, end=now, error=error)
        self._json({"type": "turn_end", "turn": turn, "metrics": m, "cancelled": m["cancelled"]})


class _Fail(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(code)
        self.code, self.detail = code, detail
