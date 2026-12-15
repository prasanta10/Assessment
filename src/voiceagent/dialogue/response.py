"""One agent response: VLM token stream -> speech chunker -> TTS -> audio out.

LLM generation and speech synthesis run as two concurrent tasks joined by a queue,
so chunk *n+1* is generated while chunk *n* is being synthesised and played.

A *speculative* response is started before the end of the user's turn is confirmed.
Its audio and text are held behind a gate; :meth:`open_gate` releases them when the
endpoint is confirmed, :meth:`cancel` throws them away if the user keeps talking.
"""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..events import AgentText, EventBus, now
from ..llm.base import LLMError, LLMRequest, StreamStats, VLMBackend
from ..metrics import TurnMetrics
from ..transport.output import Outbound
from .chunker import SpeechChunker

log = logging.getLogger(__name__)

APOLOGY = "Sorry, I can't reach my vision model right now."


class Response:
    def __init__(
        self,
        turn_id: int,
        user_text: str,
        req: LLMRequest,
        llm: VLMBackend,
        tts,
        tts_executor: ThreadPoolExecutor,
        out: Outbound,
        bus: EventBus,
        metrics: TurnMetrics,
        speculative: bool,
        first_chunk_max_words: int = 7,
        chunk_max_words: int = 24,
        slice_ms: int = 80,
    ):
        self.turn_id = turn_id
        self.user_text = user_text
        self.req = req
        self.llm = llm
        self.tts = tts
        self.tts_executor = tts_executor
        self.out = out
        self.bus = bus
        self.m = metrics
        self.speculative = speculative
        self.chunker = SpeechChunker(first_chunk_max_words, chunk_max_words)
        self.slice_samples = max(1, int(tts.sample_rate * slice_ms / 1000))
        self.stats = StreamStats()
        self.text = ""
        self.spoken: list[tuple[str, int]] = []  # (chunk text, samples) in output order
        self._gate_open = not speculative
        self._held_audio: list[bytes] = []
        self._held_text: list[str] = []
        self.task: asyncio.Task | None = None
        self.cancelled = False
        self.error: str | None = None
        self.first_audio_sent = asyncio.Event()  # set by the turn manager when the first packet leaves

    # ---- lifecycle ------------------------------------------------------------------
    def start(self) -> Response:
        self.m.mark("response_start")
        self.task = asyncio.create_task(self._run(), name=f"response-{self.turn_id}")
        return self

    @property
    def done(self) -> bool:
        return self.task is not None and self.task.done()

    @property
    def gate_open(self) -> bool:
        return self._gate_open

    def open_gate(self) -> None:
        if self._gate_open:
            return
        self._gate_open = True
        self.m.mark("gate_open")
        for d in self._held_text:
            self.bus.publish(AgentText(turn_id=self.turn_id, delta=d))
        for pcm in self._held_audio:
            self.out.send_audio(self.turn_id, pcm)
        self._held_text.clear()
        self._held_audio.clear()

    async def cancel(self) -> None:
        self.cancelled = True
        if self.task and not self.task.done():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)

    async def wait(self) -> None:
        if self.task:
            await asyncio.gather(self.task, return_exceptions=True)

    # ---- pipeline -------------------------------------------------------------------
    def _emit_text(self, delta: str) -> None:
        if self._gate_open:
            self.bus.publish(AgentText(turn_id=self.turn_id, delta=delta))
        else:
            self._held_text.append(delta)

    def _emit_audio(self, pcm: bytes) -> None:
        if self._gate_open:
            self.out.send_audio(self.turn_id, pcm)
        else:
            self._held_audio.append(pcm)

    async def _run(self) -> None:
        q: asyncio.Queue[str | None] = asyncio.Queue()
        try:
            async with asyncio.TaskGroup() as tg:  # cancelling self.task cancels both
                tg.create_task(self._generate(q))
                tg.create_task(self._speak(q))
        finally:
            self.m.mark("done")

    async def _generate(self, q: asyncio.Queue) -> None:
        self.m.mark("llm_request")
        try:
            async for delta in self.llm.stream(self.req, self.stats):
                if "llm_first_token" not in self.m.t:
                    self.m.mark("llm_first_token", self.stats.t_first_token or now())
                self.text += delta
                self._emit_text(delta)
                for chunk in self.chunker.feed(delta):
                    q.put_nowait(chunk)
            for chunk in self.chunker.flush():
                q.put_nowait(chunk)
        except LLMError as e:
            log.error("turn %d: %s", self.turn_id, e)
            self.error = str(e)
            if not self.text:
                self.text = APOLOGY
                self._emit_text(APOLOGY)
                q.put_nowait(APOLOGY)
        finally:
            q.put_nowait(None)

    async def _speak(self, q: asyncio.Queue) -> None:
        loop = asyncio.get_running_loop()
        while (chunk := await q.get()) is not None:
            self.m.mark("first_chunk")
            pcm: np.ndarray = await loop.run_in_executor(self.tts_executor, self.tts.synth, chunk)
            self.m.mark("tts_first_done")
            self.spoken.append((chunk, len(pcm)))
            data = pcm.astype("<i2").tobytes()
            step = self.slice_samples * 2
            for i in range(0, len(data), step):
                self._emit_audio(data[i : i + step])

    # ---- barge-in support ---------------------------------------------------------------
    def heard_text(self, played_samples: int) -> str:
        """Text the user actually heard, given how many samples the client played."""
        out, acc = [], 0
        for chunk, n in self.spoken:
            if acc + n <= played_samples:
                out.append(chunk)
            else:
                frac = max(0.0, (played_samples - acc) / max(1, n))
                words = chunk.split()
                k = int(len(words) * frac)
                if k:
                    out.append(" ".join(words[:k]))
                break
            acc += n
        return " ".join(out)
