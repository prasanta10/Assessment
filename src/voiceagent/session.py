"""Process-wide resources and per-connection session wiring.

Each WebSocket connection gets its own event bus and set of tasks::

    reader ─┬─ audio packets ──> AudioPipeline ──(speech events)──┐
            └─ video packets ──> VisionPipeline ─(keyframes)──────┤
                                                                   v
                                     TurnManager ──> Response (VLM -> chunker -> TTS)
                                                                   │
    Outbound (priority writer) <── UIForwarder / audio ───────────┘

Conversation state survives reconnects (keyed by ``session_id``) for ``session_ttl_s``.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .audio.asr import load_engine
from .audio.pipeline import AudioPipeline
from .audio.vad import SileroVAD
from .config import Settings
from .dialogue.context import Conversation
from .dialogue.turn_manager import Activity, TurnManager
from .events import EventBus, now
from .llm import make_backend
from .metrics import MetricsStore
from .transport.output import Outbound
from .transport.protocol import AUDIO_IN, VIDEO_IN, unpack
from .transport.ui import UIForwarder
from .tts import make_tts
from .vision.captioner import Captioner
from .vision.pipeline import VisionPipeline

log = logging.getLogger(__name__)


@dataclass
class SessionState:
    id: str
    conv: Conversation
    turn_ids: itertools.count = field(default_factory=lambda: itertools.count(1))
    last_seen: float = field(default_factory=time.time)
    connected: bool = False


class Resources:
    """Models and clients loaded once per process and shared by all sessions."""

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        t0 = time.perf_counter()
        self.vad = SileroVAD(cfg.model_path(cfg.vad_model))
        self.asr = load_engine(cfg.asr_backend, cfg.models_dir, cfg.asr_threads)
        self.tts = make_tts(cfg.tts_backend, cfg.models_dir, cfg.tts_voice, cfg.tts_length_scale)
        self.llm = make_backend(cfg)
        # single-worker executors keep per-model calls ordered and avoid oversubscription
        self.asr_executor = ThreadPoolExecutor(1, thread_name_prefix="asr")
        self.tts_executor = ThreadPoolExecutor(1, thread_name_prefix="tts")
        self.vision_executor = ThreadPoolExecutor(2, thread_name_prefix="vision")
        self.store = MetricsStore(cfg.runs_dir)
        self.sessions: dict[str, SessionState] = {}
        self.live: dict[str, dict] = {}  # session id -> live stats callbacks
        self._keepalive: asyncio.Task | None = None
        self.load_s = time.perf_counter() - t0
        log.info("models loaded in %.2fs (asr=%s tts=%s llm=%s)", self.load_s, self.asr.name, self.tts.name, self.llm.name)

    async def warmup(self) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self.tts_executor, self.tts.warmup)
        if hasattr(self.asr, "transcribe"):
            await loop.run_in_executor(self.asr_executor, self.asr.transcribe, np.zeros(16000, np.float32))
        try:
            t0 = time.perf_counter()
            await asyncio.wait_for(self.llm.warmup(), timeout=60)
            log.info("VLM warm-up ok (%.0f ms)", (time.perf_counter() - t0) * 1000)
        except Exception as e:
            log.warning("VLM warm-up failed (%s); the agent will apologise until the backend is reachable", e)
        self._keepalive = asyncio.create_task(self._keep_warm())

    async def _keep_warm(self) -> None:
        """Keep the HTTP/TLS connection to the VLM open so the first turn pays no handshake."""
        while True:
            await asyncio.sleep(self.cfg.llm_keepalive_s)
            try:
                await asyncio.wait_for(self.llm.ping(), timeout=5)
            except Exception as e:
                log.debug("keepalive ping failed: %s", e)

    async def aclose(self) -> None:
        if self._keepalive:
            self._keepalive.cancel()
        await self.llm.aclose()
        for ex in (self.asr_executor, self.tts_executor, self.vision_executor):
            ex.shutdown(wait=False, cancel_futures=True)

    def session(self, sid: str | None) -> tuple[SessionState, bool]:
        cutoff = time.time() - self.cfg.session_ttl_s
        for k in [k for k, s in self.sessions.items() if not s.connected and s.last_seen < cutoff]:
            del self.sessions[k]
        if sid and sid in self.sessions:
            st = self.sessions[sid]
            st.last_seen = time.time()
            return st, True
        sid = sid if sid and len(sid) <= 64 else uuid.uuid4().hex[:12]
        st = SessionState(sid, Conversation(self.cfg.assistant_name, self.cfg.system_prompt, history_image_turns=self.cfg.history_image_turns))
        self.sessions[sid] = st
        return st, False


async def run_session(ws, res: Resources, hello: dict) -> None:
    """Drive one client connection until it disconnects. ``ws`` is a Starlette WebSocket."""
    cfg = res.cfg
    state, resumed = res.session(hello.get("session_id"))
    state.connected = True
    bus = EventBus()
    out = Outbound(ws.send_bytes, ws.send_text, bus)
    audio = AudioPipeline(cfg, res.vad, res.asr, res.asr_executor, bus)
    vision = VisionPipeline(cfg, bus, res.vision_executor) if cfg.vision_enabled else None
    activity = Activity()
    tm = TurnManager(cfg, state.id, bus, audio, vision, res.llm, res.tts, res.tts_executor, out, state.conv,
                     res.store, activity, lambda: next(state.turn_ids))
    ui = UIForwarder(bus, out)
    tasks = [
        asyncio.create_task(out.run(), name="outbound"),
        asyncio.create_task(audio.run(), name="audio"),
        asyncio.create_task(tm.run(), name="turns"),
        asyncio.create_task(ui.run(), name="ui"),
        asyncio.create_task(ui.run_levels(), name="ui-levels"),
    ]
    if vision is not None:
        tasks.append(asyncio.create_task(vision.run(), name="vision"))
        if cfg.vision_captions:
            tasks.append(asyncio.create_task(Captioner(res.llm, vision, activity, bus, out).run(), name="captioner"))

    def live_stats() -> dict:
        return {
            "session_id": state.id,
            "audio_frames": audio.frames,
            "vad_ms_per_frame": round(1000 * audio.vad_time / max(1, audio.frames), 4),
            "audio_packets_dropped": audio.dropped_packets,
            "speculative_hits": tm.spec_hits,
            "speculative_misses": tm.spec_misses,
            "vision": vision.stats.as_dict() if vision else None,
            "bytes_out": out.bytes_out,
        }

    res.live[state.id] = {"stats": live_stats}
    out.send_json({
        "type": "hello",
        "session_id": state.id,
        "resumed": resumed,
        "turns_in_history": len(state.conv.turns),
        "audio_out": {"sample_rate": res.tts.sample_rate, "format": "pcm_s16le", "channels": 1},
        "audio_in": {"sample_rate": cfg.sample_rate, "frame_samples": cfg.frame_samples},
        "server_time_ms": now() * 1000,
        "config": cfg.public() | {"llm": f"{res.llm.name}:{getattr(res.llm, 'model', '')}", "asr": res.asr.name, "tts": res.tts.name},
    })
    log.info("session %s %s", state.id, "resumed" if resumed else "started")
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if data is not None:
                t = now()
                try:
                    pkt = unpack(data)
                except ValueError:
                    continue
                if pkt.kind == AUDIO_IN:
                    audio.submit(t, pkt.payload)
                elif pkt.kind == VIDEO_IN and vision is not None:
                    vision.submit(t, pkt.payload)
                continue
            text = msg.get("text")
            if not text:
                continue
            try:
                m = json.loads(text)
            except json.JSONDecodeError:
                continue
            kind = m.get("type")
            if kind == "ping":
                out.send_json({"type": "pong", "t": m.get("t"), "server_time_ms": now() * 1000}, priority=True)
            elif kind == "playback":
                tm.on_client_playback(m)
            elif kind == "interrupt_ack":
                tm.on_interrupt_ack(m)
            elif kind == "reset":
                state.conv.reset()
                if vision is not None:
                    vision.keyframes.clear()
                out.send_json({"type": "reset_ok"})
            elif kind == "stats":
                out.send_json({"type": "stats", **live_stats(), "summary": res.store.summary()})
    finally:
        state.connected = False
        state.last_seen = time.time()
        res.live.pop(state.id, None)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        log.info("session %s closed", state.id)
