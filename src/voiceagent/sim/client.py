"""Headless streaming client used by tests, benchmarks and the demo-video renderer.

It behaves like the browser: a *continuous* microphone stream (32 ms frames, sent in
real time, silence/noise between utterances), an optional camera stream, simulated
playback of agent audio (with flush-on-interrupt + acknowledgement), and precise
client-side timestamps. Client and server share ``time.perf_counter`` (CLOCK_MONOTONIC)
when run on the same host, so end-to-end latencies are measured without clock skew.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import websockets

from ..transport.protocol import AUDIO_IN, AUDIO_OUT, HEADER_SIZE, VIDEO_IN, pack, unpack

FRAME = 512
SR = 16000


def clock() -> float:
    return time.perf_counter()


@dataclass
class SaidUtterance:
    text: str
    t_first_speech: float = 0.0  # client time the first speech sample was captured
    t_speech_end: float = 0.0  # client time the last speech sample was captured
    done: asyncio.Event = field(default_factory=asyncio.Event)


class Mic:
    """Continuous 16 kHz microphone. ``say()`` injects speech into the stream."""

    def __init__(self, send: Callable[[bytes], asyncio.Future], noise_dbfs: float = -60.0, seed: int = 0):
        self._send = send
        self._queue: list[tuple[np.ndarray, int, int, SaidUtterance]] = []
        self._cur: tuple[np.ndarray, int, int, SaidUtterance] | None = None
        self._pos = 0
        self._seq = 0
        self.noise = 10 ** (noise_dbfs / 20)
        self.rng = np.random.default_rng(seed)
        self.recording: list[tuple[float, np.ndarray]] = []  # (send time, frame) for demo rendering
        self.record = False

    def say(self, pcm: np.ndarray, speech_start: int, speech_end: int, text: str = "") -> SaidUtterance:
        u = SaidUtterance(text)
        self._queue.append((pcm.astype(np.float32), speech_start, speech_end, u))
        return u

    def _next_frame(self, t_end: float) -> np.ndarray:
        frame = (self.rng.standard_normal(FRAME) * self.noise).astype(np.float32)
        filled = 0
        while filled < FRAME:
            if self._cur is None:
                if not self._queue:
                    break
                self._cur, self._pos = self._queue.pop(0), 0
            pcm, s0, s1, u = self._cur
            n = min(FRAME - filled, len(pcm) - self._pos)
            frame[filled : filled + n] += pcm[self._pos : self._pos + n]
            # timestamps: sample i of this frame is captured at t_end - (FRAME - i)/SR
            for idx, attr in ((s0, "t_first_speech"), (s1, "t_speech_end")):
                if self._pos <= idx < self._pos + n:
                    setattr(u, attr, t_end - (FRAME - (filled + idx - self._pos) - 1) / SR)
            self._pos += n
            filled += n
            if self._pos >= len(pcm):
                u.done.set()
                self._cur = None
        return frame

    async def run(self) -> None:
        period = FRAME / SR
        t0 = clock()
        k = 0
        while True:
            k += 1
            target = t0 + k * period
            delay = target - clock()
            if delay > 0:
                await asyncio.sleep(delay)
            t_end = clock()
            frame = self._next_frame(t_end)
            if self.record:
                self.recording.append((t_end, frame.copy()))
            pcm16 = (np.clip(frame, -1, 1) * 32767).astype("<i2").tobytes()
            self._seq += 1
            await self._send(pack(AUDIO_IN, self._seq, pcm16, ts_ms=t_end * 1000))


@dataclass
class TurnObs:
    turn_id: int
    text: str = ""
    speculative: bool = False
    t_turn_msg: float = 0.0
    t_first_audio: float = 0.0
    t_last_audio: float = 0.0
    samples: int = 0
    agent_text: str = ""
    metrics: dict | None = None
    interrupted: bool = False
    t_interrupt_msg: float = 0.0
    late_packets: int = 0  # audio packets for this turn received after its interrupt
    chunks: list[tuple[float, np.ndarray]] = field(default_factory=list)


class SimClient:
    def __init__(self, url: str = "ws://127.0.0.1:8080/ws", noise_dbfs: float = -60.0, keep_audio: bool = False):
        self.url = url
        self.ws = None
        self.out_rate = 22050
        self.session_id: str | None = None
        self.turns: dict[int, TurnObs] = {}
        self.order: list[int] = []
        self.events: list[tuple[float, dict]] = []
        self.keep_audio = keep_audio
        self.mic: Mic | None = None
        self.noise_dbfs = noise_dbfs
        self._tasks: list[asyncio.Task] = []
        self._turn_waiters: list[asyncio.Future] = []
        self._vseq = 0
        self._lock = asyncio.Lock()
        self.keyframes: list[tuple[float, dict]] = []
        self.counters = defaultdict(int)

    async def _send(self, data) -> None:
        if self.ws is not None:
            await self.ws.send(data)

    async def connect(self, session_id: str | None = None) -> dict:
        self.ws = await websockets.connect(self.url, max_size=16 * 1024 * 1024, compression=None)
        await self.ws.send(json.dumps({"type": "hello", "session_id": session_id, "client": "sim"}))
        hello = json.loads(await self.ws.recv())
        self.session_id = hello["session_id"]
        self.out_rate = hello["audio_out"]["sample_rate"]
        self.mic = Mic(self._send, self.noise_dbfs)
        self._tasks = [asyncio.create_task(self._reader()), asyncio.create_task(self.mic.run())]
        return hello

    async def close(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self.ws is not None:
            await self.ws.close()

    async def send_json(self, obj: dict) -> None:
        await self._send(json.dumps(obj))

    async def send_frame(self, jpeg: bytes) -> None:
        self._vseq += 1
        await self._send(pack(VIDEO_IN, self._vseq, jpeg, ts_ms=clock() * 1000))

    async def reset(self) -> None:
        await self.send_json({"type": "reset"})

    # ---- receive side --------------------------------------------------------------
    def _turn(self, tid: int) -> TurnObs:
        if tid not in self.turns:
            self.turns[tid] = TurnObs(tid)
            self.order.append(tid)
        return self.turns[tid]

    async def _reader(self) -> None:
        async for msg in self.ws:
            t = clock()
            if isinstance(msg, bytes):
                p = unpack(msg)
                if p.kind != AUDIO_OUT:
                    continue
                obs = self._turn(p.stream_id)
                if obs.interrupted:
                    obs.late_packets += 1
                    continue
                n = (len(msg) - HEADER_SIZE) // 2
                if not obs.t_first_audio:
                    obs.t_first_audio = t
                obs.t_last_audio = t
                obs.samples += n
                if self.keep_audio:
                    obs.chunks.append((t, np.frombuffer(p.payload, dtype="<i2").copy()))
                continue
            m = json.loads(msg)
            self.events.append((t, m))
            typ = m.get("type")
            if typ == "transcript" and m.get("final"):
                obs = self._turn(m["turn_id"])
                obs.text, obs.speculative, obs.t_turn_msg = m["text"], m.get("speculative", False), t
                for fut in self._turn_waiters:
                    if not fut.done():
                        fut.set_result(obs)
                self._turn_waiters = [f for f in self._turn_waiters if not f.done()]
            elif typ == "agent_text":
                self._turn(m["turn_id"]).agent_text += m["delta"]
            elif typ == "turn_metrics":
                self._turn(m["turn_id"]).metrics = m["metrics"]
            elif typ == "interrupt":
                obs = self._turn(m["turn_id"])
                obs.interrupted = True
                obs.t_interrupt_msg = t
                played = self.played_samples(obs, t)
                # simulated playback flush is instantaneous; report what was "heard"
                await self.send_json({"type": "interrupt_ack", "turn_id": obs.turn_id,
                                      "played_ms": 1000 * played / self.out_rate, "flush_ms": 0.0})
            elif typ == "keyframe":
                self.keyframes.append((t, m))

    def played_samples(self, obs: TurnObs, t: float) -> int:
        """Simulated speaker: playback starts at the first packet and runs in real time."""
        if not obs.t_first_audio:
            return 0
        return int(min(obs.samples, (t - obs.t_first_audio) * self.out_rate))

    def playback_end(self, obs: TurnObs) -> float:
        return obs.t_first_audio + obs.samples / self.out_rate if obs.t_first_audio else 0.0

    # ---- helpers for scripted scenarios -----------------------------------------------
    def next_turn(self) -> asyncio.Future:
        fut = asyncio.get_running_loop().create_future()
        self._turn_waiters.append(fut)
        return fut

    async def wait_first_audio(self, obs: TurnObs, timeout: float = 15.0) -> bool:
        t_end = clock() + timeout
        while not obs.t_first_audio and clock() < t_end:
            await asyncio.sleep(0.002)
        return bool(obs.t_first_audio)

    async def wait_turn_done(self, obs: TurnObs, timeout: float = 30.0, settle: float = 0.3) -> None:
        """Wait until the turn's metrics arrived and its (simulated) playback finished."""
        t_end = clock() + timeout
        while clock() < t_end:
            if obs.metrics is not None and clock() > self.playback_end(obs) + settle:
                return
            await asyncio.sleep(0.02)
