"""Audio ingestion task: PCM packets -> 32 ms frames -> VAD -> endpointing events + ASR."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..config import Settings
from ..events import (
    EventBus,
    SpeechEnded,
    SpeechPaused,
    SpeechResumed,
    SpeechStarted,
    TranscriptPartial,
    VadLevel,
)
from .asr import ASREngine, Utterance
from .vad import Endpointer, SileroVAD, VadState

log = logging.getLogger(__name__)


class AudioPipeline:
    def __init__(self, cfg: Settings, vad: SileroVAD, engine: ASREngine, asr_executor: ThreadPoolExecutor, bus: EventBus):
        self.cfg = cfg
        self.bus = bus
        self.engine = engine
        self.executor = asr_executor
        self.vad = vad.new_stream()
        self.endpointer = Endpointer(
            frame_ms=cfg.frame_ms,
            threshold=cfg.vad_threshold,
            neg_threshold=cfg.vad_neg_threshold,
            min_speech_ms=cfg.vad_min_speech_ms,
            resume_ms=cfg.vad_resume_ms,
            speculative_ms=cfg.speculative_silence_ms,
            endpoint_ms=cfg.endpoint_silence_ms,
            max_utterance_s=cfg.max_utterance_s,
        )
        self.in_q: asyncio.Queue[tuple[float, bytes]] = asyncio.Queue(maxsize=512)
        self.preroll: deque[np.ndarray] = deque(maxlen=max(1, int(cfg.preroll_ms / cfg.frame_ms)))
        self._buf = np.zeros(0, dtype=np.float32)
        self.utt: Utterance | None = None
        self._utt_seq = 0
        self._partial_task: asyncio.Task | None = None
        self.bargein_mode = False
        # stats
        self.frames = 0
        self.vad_time = 0.0
        self.dropped_packets = 0

    # ---- control surface used by the turn manager ------------------------------
    def set_bargein_mode(self, on: bool) -> None:
        """While the agent speaks, require stronger evidence before treating sound as speech."""
        self.bargein_mode = on
        ep = self.endpointer
        if on:
            ep.threshold = max(self.cfg.vad_threshold, self.cfg.bargein_threshold)
            ep.min_speech_ms = self.cfg.bargein_min_speech_ms
        else:
            ep.threshold = self.cfg.vad_threshold
            ep.min_speech_ms = self.cfg.vad_min_speech_ms

    def set_endpoint_ms(self, ms: float) -> None:
        self.endpointer.endpoint_ms = ms

    # ---- ingestion ---------------------------------------------------------------
    def submit(self, t_arrival: float, pcm16: bytes) -> None:
        try:
            self.in_q.put_nowait((t_arrival, pcm16))
        except asyncio.QueueFull:  # should never happen: VAD is ~0.2 ms/frame
            self.dropped_packets += 1

    async def run(self) -> None:
        n = self.cfg.frame_samples
        sr = self.cfg.sample_rate
        try:
            while True:
                t, pcm = await self.in_q.get()
                x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
                self._buf = np.concatenate([self._buf, x]) if len(self._buf) else x
                total = len(self._buf)
                start = 0
                while total - start >= n:
                    frame = self._buf[start : start + n]
                    start += n
                    # the packet's last sample arrived at t; earlier frames are older
                    t_frame = t - (total - start) / sr
                    self._process(frame, t_frame)
                self._buf = self._buf[start:].copy()
        finally:
            if self._partial_task:
                self._partial_task.cancel()

    def _process(self, frame: np.ndarray, t: float) -> None:
        c0 = time.perf_counter()
        p = self.vad(frame)
        self.vad_time += time.perf_counter() - c0
        self.frames += 1
        tr = self.endpointer.update(p, t)
        state = self.endpointer.state

        if self.frames % 3 == 0:
            self.bus.publish(VadLevel(p, state.value))

        if tr is None:
            if state is VadState.SILENCE:
                self.preroll.append(frame)
            elif self.utt is not None:
                self.utt.push(frame, voiced=(state is VadState.SPEECH and p >= self.endpointer.neg_threshold))
            return

        if tr.kind == "started":
            self._utt_seq += 1
            self.utt = Utterance(self.engine, self.executor, self._utt_seq)
            frames = list(self.preroll)
            self.preroll.clear()
            for f in frames:
                self.utt.push(f, voiced=False)
            self.utt.push(frame, voiced=True)
            self.bus.publish(SpeechStarted(onset_t=tr.onset_t, utterance=self.utt))
            if self.cfg.asr_partial_interval_ms > 0:
                self._partial_task = asyncio.create_task(self._partials(self.utt))
        elif tr.kind == "paused":
            if self.utt:
                self.utt.push(frame, voiced=False)
            self.bus.publish(SpeechPaused(last_voiced_t=tr.last_voiced_t))
        elif tr.kind == "resumed":
            if self.utt:
                self.utt.push(frame, voiced=True)
            self.bus.publish(SpeechResumed())
        elif tr.kind == "ended":
            if self.utt:
                self.utt.push(frame, voiced=False)
            if self._partial_task:
                self._partial_task.cancel()
                self._partial_task = None
            self.bus.publish(SpeechEnded(last_voiced_t=tr.last_voiced_t, onset_t=tr.onset_t, utterance=self.utt))
            self.utt = None

    async def _partials(self, utt: Utterance) -> None:
        interval = self.cfg.asr_partial_interval_ms / 1000
        last = ""
        try:
            while True:
                await asyncio.sleep(interval)
                if self.endpointer.state is not VadState.SPEECH or self.utt is not utt:
                    continue
                text = await utt.snapshot()
                if text and text != last:
                    last = text
                    self.bus.publish(TranscriptPartial(text=text))
        except asyncio.CancelledError:
            pass
