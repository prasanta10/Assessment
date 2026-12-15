"""Turn-taking brain: speculative turn start, endpoint confirmation, barge-in.

Timeline of a normal turn (moonshine ASR, default settings)::

    user stops ──160 ms──> PAUSED: snapshot ASR (~75 ms) -> start response (gated)
                 ──300-420 ms──> ENDED: transcript unchanged -> open gate -> audio flows
                                          (if the user resumed: response cancelled, unheard)

Barge-in: a confirmed speech onset while the agent is generating or still audible
cancels the response task (closing the VLM stream aborts generation server-side),
purges queued audio, tells the client to flush its playback buffer, and truncates the
assistant's message in the history to what the user actually heard.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from ..config import Settings
from ..events import (
    AgentAudioSent,
    BargeIn,
    EventBus,
    SpeechEnded,
    SpeechPaused,
    SpeechResumed,
    SpeechStarted,
    TurnFinished,
    TurnStarted,
    now,
)
from ..llm.base import ImagePart, VLMBackend
from ..metrics import MetricsStore, TurnMetrics, ms
from ..transport.output import Outbound
from .context import LABEL_EARLIER, LABEL_NOW, Conversation, Turn, is_complete_utterance
from .response import Response

log = logging.getLogger(__name__)


@dataclass
class Activity:
    """Who is talking right now (read by background work such as captioning)."""

    user_speaking: bool = False
    agent_busy: bool = False

    @property
    def idle(self) -> bool:
        return not (self.user_speaking or self.agent_busy)


class TurnManager:
    def __init__(
        self,
        cfg: Settings,
        session_id: str,
        bus: EventBus,
        audio,  # audio.pipeline.AudioPipeline (control surface)
        vision,  # vision.pipeline.VisionPipeline | None
        llm: VLMBackend,
        tts,
        tts_executor: ThreadPoolExecutor,
        out: Outbound,
        conv: Conversation,
        store: MetricsStore,
        activity: Activity,
        next_turn_id,
    ):
        self.cfg = cfg
        self.session_id = session_id
        self.bus = bus
        self.audio = audio
        self.vision = vision
        self.llm = llm
        self.tts = tts
        self.tts_executor = tts_executor
        self.out = out
        self.conv = conv
        self.store = store
        self.activity = activity
        self.next_turn_id = next_turn_id
        self.q = bus.subscribe(SpeechStarted, SpeechPaused, SpeechResumed, SpeechEnded, AgentAudioSent)

        self.utt = None
        self.utt_onset = 0.0
        self.utt_timeline = ""
        self.spec: Response | None = None
        self.spec_task: asyncio.Task | None = None
        self.active: Response | None = None
        self.turns: dict[int, Turn] = {}
        self.finalized: set[int] = set()
        self.playback_until = 0.0
        self.last_turn_end_t = 0.0
        self._parts: dict[int, ImagePart] = {}
        self._bg: set[asyncio.Task] = set()
        self.spec_hits = 0
        self.spec_misses = 0
        self._last_interrupted: Response | None = None

    # ---- helpers ---------------------------------------------------------------------
    def _spawn(self, coro) -> asyncio.Task:
        t = asyncio.create_task(coro)
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)
        return t

    def agent_busy(self) -> bool:
        return (self.active is not None and not self.active.done) or now() < self.playback_until

    def _part(self, item) -> ImagePart:
        p = self._parts.get(item.id)
        if p is None:
            p = self._parts[item.id] = ImagePart(item.id, item.jpeg, item.w, item.h)
            if len(self._parts) > 64:
                for k in list(self._parts)[:16]:
                    del self._parts[k]
        return p

    async def _timeline(self, before_t: float) -> str:
        """Captions of older scenes that are *not* what the camera shows now."""
        if not self.vision:
            return ""
        view = await self.vision.current_view()
        hist = self.conv.history_image_ids()
        items = [
            k for k in self.vision.keyframes
            if k.t < before_t and k.caption and k.id not in hist and (view is None or self.vision.distinct(k, [view]))
        ]
        if not items:
            return ""
        t0 = now()
        desc = "; ".join(f"{int(t0 - k.t)} s ago: {k.caption}" for k in items[-6:])
        return f"Visual timeline (older camera scenes, oldest first): {desc}."

    async def _select_images(self) -> list[tuple[str, ImagePart | None]]:
        if not self.vision or not self.cfg.vision_enabled or self.cfg.max_images_per_turn <= 0:
            return []
        view = await self.vision.current_view()
        hist = self.conv.history_image_ids()
        since = max(self.last_turn_end_t, self.utt_onset - self.cfg.turn_visual_window_s)
        earlier = [k for k in self.vision.keyframes_since(since) if view is None or k.id != view.id]
        earlier = [k for k in earlier if view is None or self.vision.distinct(k, [view])]
        budget = self.cfg.max_images_per_turn - (1 if view else 0)
        chosen: list[tuple[str, ImagePart | None]] = []
        for k in (earlier[-budget:] if budget > 0 else []):
            if k.id not in hist:
                chosen.append((LABEL_EARLIER, self._part(k)))
        if view is not None:
            # identical to an image already in the prompt history: don't pay for it twice
            chosen.append((LABEL_NOW, None if view.id in hist else self._part(view)))
        return chosen

    async def _start_response(self, text: str, m: TurnMetrics, speculative: bool) -> Response:
        turn_id = m.turn_id
        images = await self._select_images()
        turn = Turn(id=turn_id, user_text=text, images=images, timeline=self.utt_timeline)
        self.turns[turn_id] = turn
        req = self.conv.request(turn, self.cfg.llm_max_tokens, self.cfg.llm_temperature)
        sent = [img for _, img in images if img is not None]
        px = self.cfg.vision_px_per_token
        m.info.update(
            kind="turn",
            user_text=text,
            images_sent=len(sent),
            images_reused_from_history=sum(1 for _, img in images if img is None),
            image_tokens_est=sum(max(1, round(i.w / px) * round(i.h / px)) for i in sent),
            llm=f"{self.llm.name}:{getattr(self.llm, 'model', '')}",
        )
        return Response(
            turn_id, text, req, self.llm, self.tts, self.tts_executor, self.out, self.bus, m, speculative,
            self.cfg.first_chunk_max_words, self.cfg.chunk_max_words, self.cfg.audio_out_slice_ms,
        ).start()

    def _new_metrics(self) -> TurnMetrics:
        return TurnMetrics(turn_id=self.next_turn_id(), session_id=self.session_id)

    # ---- main loop ---------------------------------------------------------------------
    async def run(self) -> None:
        watcher = asyncio.create_task(self._watch())
        try:
            while True:
                ev = await self.q.get()
                try:
                    if isinstance(ev, AgentAudioSent):
                        self._on_audio_sent(ev)
                    elif isinstance(ev, SpeechStarted):
                        await self._on_start(ev)
                    elif isinstance(ev, SpeechPaused):
                        self._on_pause(ev)
                    elif isinstance(ev, SpeechResumed):
                        await self._on_resume()
                    elif isinstance(ev, SpeechEnded):
                        await self._on_end(ev)
                except Exception:
                    log.exception("turn manager failed on %s", type(ev).__name__)
        finally:
            watcher.cancel()
            await self.shutdown()

    async def shutdown(self) -> None:
        await self._drop_spec()
        if self.active:
            await self.active.cancel()
        for t in list(self._bg):
            t.cancel()

    async def _watch(self) -> None:
        """Keep the VAD in barge-in mode exactly while the agent is generating or audible."""
        while True:
            busy = self.agent_busy()
            if busy != self.activity.agent_busy:
                self.activity.agent_busy = busy
                self.audio.set_bargein_mode(busy)
            await asyncio.sleep(0.03)

    # ---- event handlers ------------------------------------------------------------------
    def _on_audio_sent(self, ev: AgentAudioSent) -> None:
        r = self.active
        if r is None or ev.turn_id != r.turn_id:
            return
        if ev.first:
            r.m.mark("first_audio_sent", ev.t)
            r.first_audio_sent.set()
        t_first = self.out.first_sent.get(r.turn_id, ev.t)
        played_by = t_first + self.out.samples_sent.get(r.turn_id, 0) / self.tts.sample_rate
        self.playback_until = max(self.playback_until, played_by + 0.25)

    async def _on_start(self, ev: SpeechStarted) -> None:
        self.activity.user_speaking = True
        if self.cfg.bargein_enabled and self.active is not None and self.agent_busy():
            await self._barge_in(self.active, detect_t=ev.t, onset_t=ev.onset_t)
        await self._drop_spec()
        self.utt = ev.utterance
        self.utt_onset = ev.onset_t
        self.utt_timeline = ""
        self.audio.set_endpoint_ms(self.cfg.endpoint_silence_ms)
        self._spawn(self._prepare_context(ev.utterance, before_t=max(self.last_turn_end_t, ev.onset_t - self.cfg.turn_visual_window_s)))

    def _on_pause(self, ev: SpeechPaused) -> None:
        if self.utt is None:
            return
        if self.spec_task and not self.spec_task.done():
            self.spec_task.cancel()
        self.spec_task = asyncio.create_task(self._speculate(self.utt, ev))

    async def _on_resume(self) -> None:
        await self._drop_spec(miss=True)
        self.audio.set_endpoint_ms(self.cfg.endpoint_silence_ms)

    async def _on_end(self, ev: SpeechEnded) -> None:
        self.activity.user_speaking = False
        utt = ev.utterance
        if utt is None or utt is not self.utt:
            return
        self.utt = None
        self.audio.set_endpoint_ms(self.cfg.endpoint_silence_ms)
        if self.spec_task:
            await asyncio.gather(self.spec_task, return_exceptions=True)
            self.spec_task = None
        t_asr = now()
        text = (await utt.final()).strip()
        self.last_turn_end_t = ev.t

        if self.spec is not None and self.spec.user_text == text:
            resp, self.spec = self.spec, None
            self.spec_hits += 1
            resp.m.mark("endpoint", ev.t)
            resp.m.info["speculative"] = True
            self._activate(resp)  # announces the turn, then releases the held text/audio
            return

        await self._drop_spec(miss=self.spec is not None)
        if not text:
            return  # noise / cough: no turn
        m = self._new_metrics()
        m.mark("onset", ev.onset_t)
        m.mark("last_voiced", ev.last_voiced_t)
        m.mark("endpoint", ev.t)
        m.mark("asr_start", t_asr)
        m.mark("asr_done")
        m.info["speculative"] = False
        self._activate(await self._start_response(text, m, speculative=False))

    async def _speculate(self, utt, ev: SpeechPaused) -> None:
        m = self._new_metrics()
        m.mark("onset", self.utt_onset)
        m.mark("last_voiced", ev.last_voiced_t)
        m.mark("pause", ev.t)
        m.mark("asr_start")
        text = (await utt.snapshot()).strip()
        m.mark("asr_done")
        if utt is not self.utt or not text:
            return
        hint = is_complete_utterance(text)
        self.audio.set_endpoint_ms(
            self.cfg.endpoint_silence_complete_ms if hint is True
            else self.cfg.endpoint_silence_incomplete_ms if hint is False
            else self.cfg.endpoint_silence_ms
        )
        m.info["endpoint_hint"] = {True: "complete", False: "incomplete", None: "unknown"}[hint]
        resp = await self._start_response(text, m, speculative=True)
        if utt is not self.utt:  # resumed/ended while we were selecting images
            await resp.cancel()
            return
        self.spec = resp

    async def _drop_spec(self, miss: bool = False) -> None:
        if self.spec_task and not self.spec_task.done():
            self.spec_task.cancel()
            await asyncio.gather(self.spec_task, return_exceptions=True)
        self.spec_task = None
        if self.spec is not None:
            await self.spec.cancel()
            self.turns.pop(self.spec.turn_id, None)
            self.spec = None
            if miss:
                self.spec_misses += 1

    def _activate(self, resp: Response) -> None:
        self.active = resp
        self.activity.agent_busy = True
        self.audio.set_bargein_mode(True)
        n_img = resp.m.info.get("images_sent", 0)
        self.bus.publish(TurnStarted(turn_id=resp.turn_id, text=resp.user_text, speculative=resp.speculative, n_images=n_img))
        resp.open_gate()
        self._spawn(self._track(resp))

    async def _track(self, resp: Response) -> None:
        await resp.wait()
        if resp.spoken and not resp.cancelled:
            # A short speculative answer can be fully synthesised before its turn is confirmed.
            # open_gate() then hands the held audio to the outbound writer, which sends it a
            # moment later; record the turn only once the first packet is out, so its TTFAB exists.
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(resp.first_audio_sent.wait(), timeout=2.0)
        if not resp.cancelled:
            self._finalize(resp, interrupted=False)

    async def _prepare_context(self, utt, before_t: float) -> None:
        """While the user talks: build the visual timeline, then pre-fill the VLM's KV cache."""
        try:
            timeline = await self._timeline(before_t)
        except Exception as e:
            log.debug("timeline failed: %s", e)
            timeline = ""
        if utt is not self.utt:
            return
        self.utt_timeline = timeline
        if self.llm.supports_prewarm and self.vision is not None:
            await self._prewarm()

    async def _prewarm(self) -> None:
        try:
            view = await self.vision.current_view()
            if view is None:
                return
            hist = self.conv.history_image_ids()
            img = None if view.id in hist else self._part(view)
            turn = Turn(id=0, user_text="...", images=[(LABEL_NOW, img)], timeline=self.utt_timeline)
            await self.llm.prewarm(self.conv.request(turn, 1, 0.0))
        except asyncio.CancelledError:
            raise
        except Exception as e:  # never let an optimisation break a turn
            log.debug("prewarm skipped: %s", e)

    # ---- barge-in ------------------------------------------------------------------------
    def _played_samples(self, resp: Response) -> int:
        t_first = self.out.first_sent.get(resp.turn_id)
        if t_first is None:
            return 0
        est = int((now() - t_first) * self.tts.sample_rate)
        return max(0, min(est, self.out.samples_sent.get(resp.turn_id, 0)))

    async def _barge_in(self, resp: Response, detect_t: float, onset_t: float) -> None:
        m = resp.m
        generating = not resp.done
        m.mark("bargein_detect", detect_t)
        self.out.interrupt(resp.turn_id)
        m.mark("interrupt_sent")
        await resp.cancel()
        m.mark("bargein_cancelled")
        self.playback_until = 0.0
        self.active = None
        self.audio.set_bargein_mode(False)
        played = self._played_samples(resp)
        self._last_interrupted = resp
        self._finalize(resp, interrupted=True, played_samples=played)
        rec = {
            "kind": "bargein",
            "turn_id": resp.turn_id,
            "session_id": self.session_id,
            "generation_active": generating,
            "speech_onset_to_detect_ms": ms(onset_t, detect_t),
            "bargein_detect_to_cancelled_ms": ms(detect_t, m.t["bargein_cancelled"]),
            "bargein_detect_to_interrupt_queued_ms": ms(detect_t, m.t["interrupt_sent"]),
            "heard_ms": round(1000 * played / self.tts.sample_rate, 1),
        }
        self.store.add(rec)
        self.bus.publish(BargeIn(turn_id=resp.turn_id, detect_t=detect_t, cancel_done_t=m.t["bargein_cancelled"]))
        log.info("barge-in on turn %d: cancelled in %.1f ms", resp.turn_id, rec["bargein_detect_to_cancelled_ms"])

    def _finalize(self, resp: Response, interrupted: bool, played_samples: int | None = None) -> None:
        turn = self.turns.get(resp.turn_id)
        if turn is None:
            return
        if resp.turn_id in self.finalized:
            if interrupted:  # interrupted during playback after generation had finished
                turn.assistant_text = resp.heard_text(played_samples or 0)
                turn.interrupted = True
            return
        self.finalized.add(resp.turn_id)
        turn.assistant_text = resp.heard_text(played_samples or 0) if interrupted else resp.text
        turn.interrupted = interrupted
        self.conv.commit(turn)
        st = resp.stats
        resp.m.info.update(
            response_text=resp.text,
            interrupted=interrupted,
            prompt_tokens=st.prompt_tokens,
            cached_tokens=st.cached_tokens,
            completion_tokens=st.completion_tokens,
            error=resp.error,
        )
        rec = resp.m.record()
        self.store.add(rec)
        self.bus.publish(TurnFinished(turn_id=resp.turn_id, interrupted=interrupted, metrics=rec))
        if len(self.turns) > 64:
            for k in sorted(self.turns)[:-32]:
                self.turns.pop(k, None)

    # ---- client feedback -------------------------------------------------------------------
    def on_client_playback(self, msg: dict) -> None:
        """Client reports its buffer state; trust it over our estimate."""
        r = self.active
        if r is None or msg.get("turn_id") != r.turn_id:
            return
        buffered = float(msg.get("buffered_ms", 0)) / 1000
        if msg.get("state") == "done" and r.done:
            self.playback_until = now()
        elif buffered > 0:
            self.playback_until = max(self.playback_until, now() + buffered + 0.1)

    def on_interrupt_ack(self, msg: dict) -> None:
        rec = {
            "kind": "bargein_ack",
            "turn_id": msg.get("turn_id"),
            "session_id": self.session_id,
            "client_flush_ms": msg.get("flush_ms"),
            "client_played_ms": msg.get("played_ms"),
        }
        self.store.add(rec)
        resp = self._last_interrupted
        turn = self.turns.get(int(msg.get("turn_id", -1)))
        if resp is not None and turn is not None and resp.turn_id == turn.id and msg.get("played_ms") is not None:
            # the client knows exactly how much audio it played: refine the truncated history
            turn.assistant_text = resp.heard_text(int(float(msg["played_ms"]) / 1000 * self.tts.sample_rate))
