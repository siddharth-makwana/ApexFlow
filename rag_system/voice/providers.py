"""Speech-to-text and text-to-speech providers behind one small interface, picked from rag_system/voice.yaml."""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import requests
import yaml

from rag_system.voice.audio import pcm_to_float, wav_bytes


class SpeechError(Exception):
    pass


@dataclass
class Transcript:
    text: str
    ms: float
    provider: str


class FasterWhisperSTT:
    local = True

    def __init__(self, name: str, cfg: Dict[str, Any], models_dir: str):
        self.name, self.cfg, self.models_dir = name, cfg, models_dir
        self._model = None
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                root = Path(self.models_dir) / "whisper"  # a pre-downloaded copy if present, else the Hugging Face cache
                self._model = WhisperModel(self.cfg.get("model", "base.en"), device="cpu",
                                           compute_type=self.cfg.get("compute_type", "int8"),
                                           download_root=str(root) if root.exists() else None)
        return self._model

    def transcribe(self, pcm: bytes) -> Transcript:
        t0 = time.perf_counter()
        model = self.load()
        segments, _ = model.transcribe(pcm_to_float(pcm), language="en", beam_size=1, vad_filter=False,
                                       condition_on_previous_text=False, without_timestamps=True)
        text = " ".join(s.text.strip() for s in segments).strip()
        return Transcript(text, (time.perf_counter() - t0) * 1000, self.name)


class GroqWhisperSTT:
    local = False

    def __init__(self, name: str, cfg: Dict[str, Any], models_dir: str):
        self.name, self.cfg = name, cfg

    def load(self):
        return None

    def transcribe(self, pcm: bytes) -> Transcript:
        key = os.environ.get(self.cfg.get("api_key_env", "GROQ_API_KEY"), "")
        if not key:
            raise SpeechError("GROQ_API_KEY is not set")
        t0 = time.perf_counter()
        try:
            r = requests.post("https://api.groq.com/openai/v1/audio/transcriptions",
                              headers={"Authorization": f"Bearer {key}"},
                              files={"file": ("speech.wav", wav_bytes(pcm), "audio/wav")},
                              data={"model": self.cfg.get("model", "whisper-large-v3-turbo"), "language": "en",
                                    "temperature": "0", "response_format": "json"}, timeout=30)
        except requests.RequestException as exc:
            raise SpeechError(f"groq whisper: {exc}") from exc
        if r.status_code >= 400:
            raise SpeechError(f"groq whisper: HTTP {r.status_code} {r.text[:120]}")
        return Transcript(r.json().get("text", "").strip(), (time.perf_counter() - t0) * 1000, self.name)


class PiperTTS:
    local = True

    def __init__(self, name: str, cfg: Dict[str, Any], models_dir: str):
        self.name, self.cfg = name, cfg
        self.path = Path(models_dir) / "piper" / f"{cfg.get('voice', 'en_US-lessac-medium')}.onnx"
        self._voice = None
        self._lock = threading.Lock()
        self.sample_rate = 22050

    def load(self):
        with self._lock:
            if self._voice is None:
                from piper import PiperVoice

                if not self.path.exists():
                    raise SpeechError(f"Piper voice missing: {self.path} (python -m piper.download_voices {self.cfg.get('voice')} "
                                      f"--data-dir {self.path.parent})")
                self._voice = PiperVoice.load(str(self.path))
                self.sample_rate = self._voice.config.sample_rate
        return self._voice

    def synthesize(self, text: str) -> Iterator[bytes]:
        """Yields 16-bit PCM chunks (Piper returns one chunk per sentence)."""
        v = self.load()
        for chunk in v.synthesize(text):
            yield chunk.audio_int16_bytes


STT_TYPES = {"faster_whisper": FasterWhisperSTT, "groq_whisper": GroqWhisperSTT}
TTS_TYPES = {"piper": PiperTTS}


class SpeechRegistry:
    def __init__(self, path: str, models_dir: str):
        cfg = yaml.safe_load(Path(path).read_text())
        self.stt_default = cfg["stt"]["default"]
        self.tts_default = cfg["tts"]["default"]
        self.stt = {n: STT_TYPES[c["type"]](n, c, models_dir) for n, c in cfg["stt"]["providers"].items()}
        self.tts = {n: TTS_TYPES[c["type"]](n, c, models_dir) for n, c in cfg["tts"]["providers"].items()}

    def pick_stt(self, name: Optional[str], private: bool):
        p = self.stt.get(name or self.stt_default)
        if p is None:
            raise SpeechError(f"unknown STT provider '{name}'")
        if private and not p.local:
            raise SpeechError("Private mode: cloud speech-to-text is not allowed")
        return p

    def pick_tts(self, name: Optional[str] = None):
        return self.tts[name or self.tts_default]

    def preload(self) -> None:
        for p in (self.stt[self.stt_default], self.tts[self.tts_default]):
            try:
                p.load()
            except Exception:  # noqa: BLE001 - reported on first use
                pass
