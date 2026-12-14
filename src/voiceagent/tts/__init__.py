"""Text-to-speech backends. ``synth`` is blocking and runs on a worker thread."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class PiperTTS:
    """Piper (VITS, ONNX) on CPU: ~0.04 real-time factor, ~60 ms for a 6-word clause."""

    def __init__(self, model_path: str | Path, length_scale: float = 1.0):
        from piper_tts import PiperVoice, SynthesisConfig

        if not Path(model_path).exists():
            raise FileNotFoundError(f"Piper voice not found at {model_path}; run `make models`")
        self.voice = PiperVoice.load(str(model_path))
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


def make_tts(backend: str, models_dir: str | Path, voice: str, length_scale: float = 1.0):
    if backend == "mock":
        return MockTTS()
    if backend == "piper":
        p = Path(voice)
        return PiperTTS(p if p.is_absolute() else Path(models_dir) / p, length_scale)
    raise ValueError(f"unknown tts_backend {backend!r} (piper | mock)")
