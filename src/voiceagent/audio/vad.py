"""Voice activity detection: Silero VAD (ONNX) + a hysteresis endpointing state machine.

The state machine separates *speculative* end-of-turn (a short pause, used to start
the response early) from the *confirmed* end-of-turn (a longer pause). If the user
keeps talking after a speculative pause, a ``resumed`` transition lets the turn
manager cancel the speculative response before any audio was played.

    SILENCE --(>= min_speech of prob>=thr)--> SPEECH          emits started
    SPEECH  --(silence >= speculative_ms)---> PAUSED          emits paused
    PAUSED  --(>= resume_ms of prob>=thr)---> SPEECH          emits resumed
    PAUSED  --(silence >= endpoint_ms)------> SILENCE         emits ended
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None


class SileroVAD:
    """Stateless wrapper around the shared ONNX session; per-stream state lives in VadStream."""

    WINDOW = 512  # samples @ 16 kHz
    CONTEXT = 64  # Silero v5 expects the previous 64 samples prepended

    def __init__(self, model_path: str | Path, threads: int = 1):
        if ort is None:
            raise RuntimeError("onnxruntime is required for Silero VAD")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
        self._sr = np.array(16000, dtype=np.int64)

    def new_stream(self) -> "VadStream":
        return VadStream(self)


class VadStream:
    def __init__(self, vad: SileroVAD):
        self.vad = vad
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.ctx = np.zeros(SileroVAD.CONTEXT, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        """frame: float32 [-1, 1], exactly 512 samples."""
        x = np.concatenate([self.ctx, frame])[None, :]
        out, self.state = self.vad.session.run(None, {"input": x, "state": self.state, "sr": self.vad._sr})
        self.ctx = frame[-SileroVAD.CONTEXT :]
        return float(out[0, 0])


class VadState(enum.Enum):
    SILENCE = "silence"
    SPEECH = "speech"
    PAUSED = "paused"


@dataclass
class Transition:
    kind: str  # started | paused | resumed | ended
    t: float  # time of the frame that caused the transition
    onset_t: float = 0.0
    last_voiced_t: float = 0.0


class Endpointer:
    """Pure-Python endpointing logic (unit-testable without any model)."""

    def __init__(
        self,
        frame_ms: float = 32.0,
        threshold: float = 0.5,
        neg_threshold: float = 0.35,
        min_speech_ms: float = 96,
        resume_ms: float = 64,
        speculative_ms: float = 160,
        endpoint_ms: float = 420,
        max_utterance_s: float = 30.0,
    ):
        self.frame_ms = frame_ms
        self.threshold = threshold
        self.neg_threshold = neg_threshold
        self.min_speech_ms = min_speech_ms
        self.resume_ms = resume_ms
        self.speculative_ms = speculative_ms
        self.endpoint_ms = endpoint_ms
        self.max_utterance_s = max_utterance_s
        self.state = VadState.SILENCE
        self._run = 0
        self._run_start = 0.0
        self._silence = 0
        self._resume = 0
        self.onset_t = 0.0
        self.last_voiced_t = 0.0

    def frames(self, ms: float) -> int:
        return max(1, int(round(ms / self.frame_ms)))

    def update(self, prob: float, t: float) -> Transition | None:
        if self.state is VadState.SILENCE:
            if prob >= self.threshold:
                if self._run == 0:
                    self._run_start = t - self.frame_ms / 1000.0
                self._run += 1
                if self._run >= self.frames(self.min_speech_ms):
                    self.state = VadState.SPEECH
                    self.onset_t = self._run_start
                    self.last_voiced_t = t
                    self._silence = 0
                    self._run = 0
                    return Transition("started", t, onset_t=self.onset_t)
            else:
                self._run = 0
            return None

        if self.state is VadState.SPEECH:
            if prob >= self.neg_threshold:
                self.last_voiced_t = t
                self._silence = 0
            else:
                self._silence += 1
            if t - self.onset_t > self.max_utterance_s:
                return self._end(t)
            if self._silence >= self.frames(self.speculative_ms):
                self.state = VadState.PAUSED
                self._resume = 0
                return Transition("paused", t, onset_t=self.onset_t, last_voiced_t=self.last_voiced_t)
            return None

        # PAUSED
        if prob >= self.threshold:
            self._resume += 1
            if self._resume >= self.frames(self.resume_ms):
                self.state = VadState.SPEECH
                self.last_voiced_t = t
                self._silence = 0
                return Transition("resumed", t, onset_t=self.onset_t)
        else:
            self._resume = 0
        self._silence += 1
        if self._silence >= self.frames(self.endpoint_ms):
            return self._end(t)
        return None

    def _end(self, t: float) -> Transition:
        self.state = VadState.SILENCE
        self._run = 0
        self._silence = 0
        return Transition("ended", t, onset_t=self.onset_t, last_voiced_t=self.last_voiced_t)

    @property
    def silence_ms(self) -> float:
        return self._silence * self.frame_ms
