"""Voice activity detection: Silero VAD per 32 ms frame, plus an endpointer that turns frame probabilities into utterances."""
from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import Callable, Deque, List, Optional

import numpy as np

from rag_system.voice.audio import FRAME_BYTES, FRAME_SAMPLES, pcm_to_float

FRAME_MS = FRAME_SAMPLES * 1000 / 16000  # 32 ms


class SileroVAD:
    """One instance per call (the model keeps state between frames)."""

    def __init__(self) -> None:
        from silero_vad import load_silero_vad

        self.model = load_silero_vad(onnx=True)  # a fresh wrapper per call (~4 ms once loaded): its state must not be shared
        self.reset()

    def reset(self) -> None:
        self.model.reset_states()

    def prob(self, frame_pcm: bytes) -> float:
        import torch

        x = torch.from_numpy(pcm_to_float(frame_pcm))
        return float(self.model(x, 16000).item())


@dataclass
class Utterance:
    pcm: bytes
    speech_ms: float
    end_silence_ms: float  # silence the endpointer waited for before declaring the end
    last_voiced_at: float  # time.time() when the last voiced frame ARRIVED (the "end of speech" the server knows)
    first_voiced_at: float


class Endpointer:
    """Frame-driven state machine. `feed(frame, now)` returns events: ("speech_start", now) and ("utterance", Utterance).
    Speech starts after `start_frames` consecutive voiced frames; it ends after `end_silence_ms` of non-voiced frames
    (hysteresis: on above `on`, off below `off`). A pre-roll keeps the quiet onset of the first word."""

    def __init__(self, prob_fn: Callable[[bytes], float], *, end_silence_ms: int = 600, start_frames: int = 3, on: float = 0.5,
                 off: float = 0.35, preroll_frames: int = 8, max_utterance_s: float = 20.0, min_speech_ms: int = 250):
        self.prob_fn = prob_fn
        self.end_frames = max(1, int(end_silence_ms / FRAME_MS))
        self.start_frames, self.on, self.off = start_frames, on, off
        self.preroll: Deque[bytes] = collections.deque(maxlen=preroll_frames)
        self.max_frames = int(max_utterance_s * 1000 / FRAME_MS)
        self.min_speech_frames = int(min_speech_ms / FRAME_MS)
        self.reset()

    def reset(self) -> None:
        self.in_speech = False
        self.voiced_run = 0
        self.silence_run = 0
        self.frames: List[bytes] = []
        self.voiced_frames = 0
        self.first_voiced_at = 0.0
        self.last_voiced_at = 0.0
        self._pending_start_at = 0.0

    def feed(self, frame: bytes, now: float) -> List[tuple]:
        events: List[tuple] = []
        p = self.prob_fn(frame)
        voiced = p >= (self.off if self.in_speech else self.on)
        if not self.in_speech:
            self.preroll.append(frame)
            if voiced:
                if self.voiced_run == 0:
                    self._pending_start_at = now
                self.voiced_run += 1
                if self.voiced_run >= self.start_frames:
                    self.in_speech = True
                    self.frames = list(self.preroll)
                    self.voiced_frames = self.voiced_run
                    self.first_voiced_at = self._pending_start_at
                    self.last_voiced_at = now
                    self.silence_run = 0
                    events.append(("speech_start", self._pending_start_at))
            else:
                self.voiced_run = 0
            return events
        self.frames.append(frame)
        if voiced:
            self.voiced_frames += 1
            self.silence_run = 0
            self.last_voiced_at = now
        else:
            self.silence_run += 1
        if self.silence_run >= self.end_frames or len(self.frames) >= self.max_frames:
            if self.voiced_frames >= self.min_speech_frames:
                events.append(("utterance", Utterance(b"".join(self.frames), self.voiced_frames * FRAME_MS,
                                                      self.silence_run * FRAME_MS, self.last_voiced_at, self.first_voiced_at)))
            else:
                events.append(("noise", None))
            self.reset()
            self.preroll.clear()
        return events
