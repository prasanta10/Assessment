"""Speech recognition backends (sherpa-onnx, CPU).

* ``moonshine-base`` / ``moonshine-tiny`` (default): non-streaming but very fast
  (~75 ms / ~45 ms for a 2 s utterance on a laptop CPU). Its cost is hidden by
  speculative endpointing: the transcript is computed during the pause, before the
  end-of-turn is confirmed.
* ``nemo-streaming``: cache-aware streaming FastConformer transducer (80 ms chunks),
  decodes continuously while the user speaks.
* ``openai``: any OpenAI-compatible ``/audio/transcriptions`` endpoint, e.g. Whisper
  large-v3-turbo served by vLLM on the GPU host (``deploy/vllm/serve_asr.sh``), Groq or OpenAI.
  Much more accurate than the CPU models on real (far-field, accented) speech, and it frees
  the laptop CPU; it needs the network round trip, which is hidden the same way.

The :class:`Utterance` object is what the rest of the system sees. It caches the
transcript by "voiced audio length" so that a confirmed end-of-turn reuses the
speculative transcript when nothing was said in between (zero extra ASR latency).
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import re
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

MODEL_DIRS = {
    "moonshine-base": "asr/sherpa-onnx-moonshine-base-en-quantized-2026-02-27",
    "moonshine-tiny": "asr/sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27",
    "nemo-streaming": "asr/sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8",
}


def _collapse_repeats(words: list[str], n: int) -> list[str]:
    """Collapse consecutive repeats of any n-gram (n=1 needs 3+ copies: 'bye bye' is fine)."""
    min_copies = 3 if n == 1 else 2
    out: list[str] = []
    i = 0
    while i < len(words):
        gram = words[i : i + n]
        j, copies = i + n, 1
        while len(gram) == n and words[j : j + n] == gram:
            j += n
            copies += 1
        if copies >= min_copies:
            out.extend(gram)
            i = j
        else:
            out.append(words[i])
            i += 1
    return out


def clean_transcript(text: str, duration_s: float) -> str:
    """Remove decoder repetition loops (a known failure mode of small seq2seq ASR)."""
    words = re.sub(r"\s+", " ", text).strip().split()
    if not words:
        return ""
    for n in range(8, 0, -1):
        words = _collapse_repeats(words, n)
    # a loop cut off mid-way leaves "X ... <prefix of X>": drop the restarted tail
    for L in range(len(words) // 2, 2, -1):
        if [w.lower() for w in words[-L:]] == [w.lower() for w in words[:L]]:
            words = words[:-L]
            break
    max_words = int(4.5 * duration_s) + 4  # nobody speaks faster than ~4.5 words/s
    return " ".join(words[:max_words])


class ASREngine:
    name = "base"
    streaming = False

    def create_session(self):  # pragma: no cover - interface
        raise NotImplementedError


class MoonshineEngine(ASREngine):
    streaming = False

    def __init__(self, model_dir: Path, threads: int = 4, name: str = "moonshine"):
        import sherpa_onnx

        self.name = name
        self.rec = sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
            encoder=str(model_dir / "encoder_model.ort"),
            decoder=str(model_dir / "decoder_model_merged.ort"),
            tokens=str(model_dir / "tokens.txt"),
            num_threads=threads,
        )

    def transcribe(self, audio: np.ndarray) -> str:
        st = self.rec.create_stream()
        st.accept_waveform(16000, audio)
        self.rec.decode_stream(st)
        return clean_transcript(st.result.text, len(audio) / 16000)

    def create_session(self):
        return _OfflineSession(self)


class _OfflineSession:
    def __init__(self, engine: MoonshineEngine):
        self.engine = engine
        self.chunks: list[np.ndarray] = []

    def push(self, samples: np.ndarray) -> None:
        self.chunks.append(samples)

    def snapshot(self) -> str:
        if not self.chunks:
            return ""
        return self.engine.transcribe(np.concatenate(self.chunks))

    def final(self) -> str:
        return self.snapshot()


class OpenAITranscriptionEngine(ASREngine):
    """Remote, non-streaming ASR through an OpenAI-compatible transcription API."""

    streaming = False

    def __init__(self, base_url: str, model: str, api_key: str | None = None, language: str = "en",
                 timeout_s: float = 10.0):
        import httpx

        if not base_url:
            raise ValueError("VA_ASR_BASE_URL must be set for the 'openai' ASR backend")
        self.name = f"openai:{model.rsplit('/', 1)[-1]}"
        self.model, self.language = model, language
        self.url = base_url.rstrip("/") + "/audio/transcriptions"
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        # one keep-alive connection, reused for every request (no TCP/TLS setup per utterance)
        self.http = httpx.Client(timeout=timeout_s, headers=headers)

    def transcribe(self, audio: np.ndarray) -> str:
        if len(audio) < 1600:  # < 0.1 s: nothing to transcribe
            return ""
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        try:
            r = self.http.post(self.url, files={"file": ("utterance.wav", buf.getvalue(), "audio/wav")},
                               data={"model": self.model, "language": self.language, "temperature": "0",
                                     "response_format": "json"})
            r.raise_for_status()
            text = r.json().get("text", "")
        except Exception as e:  # an unreachable ASR server must not break the session
            log.warning("transcription failed: %s", e)
            return ""
        return clean_transcript(text, len(audio) / 16000)

    def create_session(self):
        return _OfflineSession(self)


class NemoStreamingEngine(ASREngine):
    streaming = True

    def __init__(self, model_dir: Path, threads: int = 2):
        import sherpa_onnx

        self.name = "nemo-streaming"
        self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(model_dir / "tokens.txt"),
            encoder=str(model_dir / "encoder.int8.onnx"),
            decoder=str(model_dir / "decoder.int8.onnx"),
            joiner=str(model_dir / "joiner.int8.onnx"),
            num_threads=threads,
            model_type="nemo_transducer",
        )

    def create_session(self):
        return _StreamingSession(self)


class _StreamingSession:
    TAIL_S = 0.6  # right-context padding fed at finalization

    def __init__(self, engine: NemoStreamingEngine):
        self.rec = engine.rec
        self.stream = self.rec.create_stream()
        self.n = 0
        self.done = False

    def push(self, samples: np.ndarray) -> None:
        if self.done:
            return
        self.stream.accept_waveform(16000, samples)
        self.n += len(samples)
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)

    def snapshot(self) -> str:
        return self.rec.get_result(self.stream).strip()

    def final(self) -> str:
        if not self.done:
            self.stream.accept_waveform(16000, np.zeros(int(self.TAIL_S * 16000), np.float32))
            self.stream.input_finished()
            while self.rec.is_ready(self.stream):
                self.rec.decode_stream(self.stream)
            self.done = True
        return clean_transcript(self.rec.get_result(self.stream), self.n / 16000)


class MockEngine(ASREngine):
    """Returns a fixed transcript; for tests that do not have models available."""

    name = "mock"

    def __init__(self, text: str = "what do you see"):
        self.text = text

    def create_session(self):
        eng = self

        class _S:
            def push(self, samples):
                pass

            def snapshot(self):
                return eng.text

            def final(self):
                return eng.text

        return _S()


def engine_from_settings(cfg) -> ASREngine:
    """Build the configured ASR engine from :class:`~voiceagent.config.Settings`."""
    if cfg.asr_backend == "openai":
        return OpenAITranscriptionEngine(cfg.asr_base_url, cfg.asr_model, os.environ.get(cfg.asr_api_key_env),
                                         cfg.asr_language)
    return load_engine(cfg.asr_backend, cfg.models_dir, cfg.asr_threads)


def load_engine(backend: str, models_dir: str | Path, threads: int = 4) -> ASREngine:
    if backend == "mock":
        return MockEngine()
    rel = MODEL_DIRS.get(backend)
    if rel is None:
        raise ValueError(f"unknown ASR backend {backend!r}; choose from {sorted(MODEL_DIRS)} or 'mock'")
    path = Path(models_dir) / rel
    if not path.exists():
        raise FileNotFoundError(f"ASR model not found at {path}; run `make models`")
    if backend.startswith("moonshine"):
        return MoonshineEngine(path, threads=threads, name=backend)
    return NemoStreamingEngine(path, threads=min(threads, 2))


class Utterance:
    """One user utterance: buffered audio + incremental ASR, safe to use from asyncio.

    All recognizer calls run on a single worker thread (ordered, never blocks the event
    loop). ``snapshot()`` results are cached by the amount of *voiced* audio seen, so
    asking again after a silence-only stretch is free.
    """

    def __init__(self, engine: ASREngine, executor: ThreadPoolExecutor, utt_id: int):
        self.engine = engine
        self.executor = executor
        self.utt_id = utt_id
        self.session = engine.create_session()
        self.samples = 0
        self.voiced_until = 0  # sample index at the end of the last voiced frame
        self._cache: tuple[int, str] | None = None
        self._inflight: tuple[int, asyncio.Future] | None = None
        self._final: str | None = None
        self.asr_ms: list[float] = []
        self._loop = asyncio.get_running_loop()
        self._pending_push: asyncio.Future | None = None

    def push(self, frame: np.ndarray, voiced: bool) -> None:
        self.samples += len(frame)
        if voiced:
            self.voiced_until = self.samples
        if self.engine.streaming:
            # decode in the worker thread; chained futures keep order
            self._pending_push = self._loop.run_in_executor(self.executor, self.session.push, frame)
        else:
            self.session.push(frame)

    async def snapshot(self) -> str:
        key = self.voiced_until
        if self._cache and self._cache[0] == key:
            return self._cache[1]
        if self._inflight and self._inflight[0] == key:
            return await self._inflight[1]
        fut = self._loop.run_in_executor(self.executor, self._timed, self.session.snapshot)
        self._inflight = (key, fut)
        text = await fut
        self._cache = (key, text)
        return text

    async def final(self) -> str:
        if self._final is not None:
            return self._final
        if not self.engine.streaming:
            self._final = await self.snapshot()
        else:
            self._final = await self._loop.run_in_executor(self.executor, self._timed, self.session.final)
        return self._final

    def _timed(self, fn) -> str:
        import time

        t0 = time.perf_counter()
        out = fn()
        self.asr_ms.append((time.perf_counter() - t0) * 1000)
        return out
