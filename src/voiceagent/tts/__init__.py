"""Text-to-speech backends. ``synth`` is blocking and runs on a worker thread."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class PiperTTS:
    """Piper (VITS, ONNX) on CPU: ~0.04 real-time factor, ~60 ms for a short first clause.

    ``threads`` caps ONNX Runtime's intra-op pool. Piper's default (one thread per core) is
    slower even on an idle CPU, and about 3x slower when the browser and a screen recorder
    compete for the cores (first clause: 61 vs 103 ms idle, 105 vs 321 ms under load).
    """

    def __init__(self, model_path: str | Path, length_scale: float = 1.0, threads: int = 4):
        import onnxruntime as ort
        from piper_tts import PiperVoice, SynthesisConfig

        if not Path(model_path).exists():
            raise FileNotFoundError(f"Piper voice not found at {model_path}; run `make models`")
        self.voice = PiperVoice.load(str(model_path))
        if threads > 0:
            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = 1
            self.voice.session = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.sample_rate = int(self.voice.config.sample_rate)
        self._cfg = SynthesisConfig(length_scale=length_scale)
        self.name = f"piper:{Path(model_path).stem}"

    def synth(self, text: str) -> np.ndarray:
        chunks = [c.audio_int16_array for c in self.voice.synthesize(text, self._cfg)]
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)

    def warmup(self) -> None:
        self.synth("Warming up.")


class MockTTS:
    """Fast deterministic 'speech' (a soft tone, 70 ms per word) for tests without models."""

    name = "mock"

    def __init__(self, sample_rate: int = 22050, ms_per_word: float = 70.0, compute_ms_per_word: float = 0.0):
        self.sample_rate = sample_rate
        self.ms_per_word = ms_per_word
        self.compute_ms_per_word = compute_ms_per_word

    def synth(self, text: str) -> np.ndarray:
        import time

        words = max(1, len(re.findall(r"\w+", text)))
        if self.compute_ms_per_word:
            time.sleep(words * self.compute_ms_per_word / 1000)
        n = int(self.sample_rate * words * self.ms_per_word / 1000)
        t = np.arange(n) / self.sample_rate
        return (2000 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)

    def warmup(self) -> None:
        return None


def make_tts(backend: str, models_dir: str | Path, voice: str, length_scale: float = 1.0, threads: int = 4):
    if backend == "mock":
        return MockTTS()
    if backend == "piper":
        p = Path(voice)
        return PiperTTS(p if p.is_absolute() else Path(models_dir) / p, length_scale, threads)
    raise ValueError(f"unknown tts_backend {backend!r} (piper | mock)")
