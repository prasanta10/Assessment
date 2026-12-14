"""Vision ingestion task: JPEG frames -> analysis -> keyframes -> visual memory.

The model never sees raw frames. It sees a small number of :class:`VisualItem`
images (keyframes, or the sharpest *current view* at the end of a turn), resized
to ``image_max_side`` and re-encoded once. Perceptually identical frames are mapped
onto the *same* item, so the same bytes are re-sent and the VLM server's prefix
cache (vLLM APC) can reuse the already-encoded image tokens.
"""

from __future__ import annotations

import asyncio
import base64
import io
import itertools
import logging
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..config import Settings
from ..events import EventBus, Keyframe, now
from .frame_filter import FrameAnalysis, FrameFilter, SceneThresholds, analyze, compare

log = logging.getLogger(__name__)
_ids = itertools.count(1)


@dataclass(eq=False)
class VisualItem:
    id: int
    t: float
    jpeg: bytes  # resized, ready to send
    w: int
    h: int
    z: np.ndarray
    dhash: int
    chroma: np.ndarray
    kind: str  # keyframe | view
    caption: str | None = None
    thumb_b64: str = ""


def prepare_image(jpeg: bytes, max_side: int, quality: int) -> tuple[bytes, int, int, str]:
    im = Image.open(io.BytesIO(jpeg))
    im.draft("RGB", (max_side, max_side))
    im = im.convert("RGB")
    w, h = im.size
    scale = max_side / max(w, h)
    if scale < 1:
        im = im.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality, optimize=False)
    th = im.copy()
    th.thumbnail((160, 120))
    tb = io.BytesIO()
    th.save(tb, "JPEG", quality=70)
    return buf.getvalue(), im.size[0], im.size[1], base64.b64encode(tb.getvalue()).decode()


class VisionStats:
    def __init__(self):
        self.frames_in = 0
        self.frames_dropped = 0
        self.frames_analyzed = 0
        self.analyze_ms = 0.0
        self.keyframes = 0
        self.views_prepared = 0
        self.view_reuse = 0
        self.prepare_ms = 0.0
        self.bytes_in = 0

    def as_dict(self) -> dict:
        n = max(1, self.frames_analyzed)
        prepared = self.keyframes + self.views_prepared
        return {
            "frames_in": self.frames_in,
            "frames_dropped_backpressure": self.frames_dropped,
            "frames_analyzed": self.frames_analyzed,
            "analyze_ms_avg": round(self.analyze_ms / n, 3),
            "keyframes": self.keyframes,
            "views_prepared": self.views_prepared,
            "view_reuse": self.view_reuse,
            "full_decodes": prepared,
            "full_decode_ratio": round(prepared / max(1, self.frames_in), 4),
            "prepare_ms_avg": round(self.prepare_ms / max(1, prepared), 3),
            "mbytes_in": round(self.bytes_in / 1e6, 2),
        }


class VisionPipeline:
    def __init__(self, cfg: Settings, bus: EventBus, executor: ThreadPoolExecutor):
        self.cfg = cfg
        self.bus = bus
        self.executor = executor
        self.in_q: asyncio.Queue[tuple[float, bytes]] = asyncio.Queue(maxsize=2)
        self.th = SceneThresholds(cfg.keyframe_change_threshold, cfg.keyframe_hash_threshold, cfg.keyframe_chroma_threshold)
        self.filter = FrameFilter(self.th, cfg.motion_threshold, cfg.stable_frames, cfg.keyframe_refresh_s)
        self.keyframes: deque[VisualItem] = deque(maxlen=cfg.keyframe_buffer)
        self.stats = VisionStats()
        self.last_frame_t = 0.0
        self._view: VisualItem | None = None
        self._lock = asyncio.Lock()  # filter state is touched by run() and current_view()
        self.epoch = 0  # bumped by reset(): results computed for an older epoch are discarded

    def reset(self) -> None:
        """Forget all visual state (keyframes, current keyframe reference, cached view, queued frames)."""
        self.epoch += 1
        self.keyframes.clear()
        self._view = None
        self.filter = FrameFilter(self.th, self.cfg.motion_threshold, self.cfg.stable_frames, self.cfg.keyframe_refresh_s)
        while not self.in_q.empty():
            self.in_q.get_nowait()

    def submit(self, t: float, jpeg: bytes) -> None:
        """Latest-frame-wins queue: when analysis lags, old frames are dropped, never audio."""
        self.stats.frames_in += 1
        self.stats.bytes_in += len(jpeg)
        if self.in_q.full():
            try:
                self.in_q.get_nowait()
                self.stats.frames_dropped += 1
            except asyncio.QueueEmpty:
                pass
        self.in_q.put_nowait((t, bytes(jpeg)))

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            t, jpeg = await self.in_q.get()
            epoch = self.epoch
            c0 = time.perf_counter()
            try:
                a = await loop.run_in_executor(self.executor, analyze, jpeg, t)
            except Exception as e:  # corrupt frame: skip, keep going
                log.warning("bad frame: %s", e)
                continue
            self.stats.analyze_ms += (time.perf_counter() - c0) * 1000
            self.stats.frames_analyzed += 1
            if epoch != self.epoch:
                continue  # reset while this frame was being analysed
            self.last_frame_t = t
            async with self._lock:
                kf = self.filter.step(a)
            if kf is not None:
                item = await self._prepare(kf, "keyframe")
                if epoch != self.epoch:
                    continue  # reset while the keyframe was being encoded
                self.keyframes.append(item)
                self.stats.keyframes += 1
                self.bus.publish(Keyframe(kf_id=item.id, change=kf.change, sharpness=kf.sharpness, thumb=item.thumb_b64))

    async def _prepare(self, a: FrameAnalysis, kind: str) -> VisualItem:
        loop = asyncio.get_running_loop()
        c0 = time.perf_counter()
        jpeg, w, h, thumb = await loop.run_in_executor(
            self.executor, prepare_image, a.jpeg, self.cfg.image_max_side, self.cfg.image_jpeg_quality
        )
        self.stats.prepare_ms += (time.perf_counter() - c0) * 1000
        if kind == "view":
            self.stats.views_prepared += 1
        return VisualItem(next(_ids), a.t, jpeg, w, h, a.z, a.dhash, a.chroma, kind, thumb_b64=thumb)

    def camera_active(self) -> bool:
        return self.last_frame_t > 0 and now() - self.last_frame_t < self.cfg.camera_stale_s

    def _same(self, a, item: VisualItem) -> bool:
        return self.th.is_same(*compare(a, item, self.th))

    async def current_view(self) -> VisualItem | None:
        """Best image of what the camera sees *now*; reuses an identical earlier item."""
        if not self.camera_active():
            return None
        async with self._lock:
            a = self.filter.best_recent()
        if a is None:
            return None
        epoch = self.epoch
        for cand in [self._view, *reversed(self.keyframes)]:
            if cand is not None and self._same(a, cand):
                self.stats.view_reuse += 1
                return cand
        view = await self._prepare(a, "view")
        if epoch == self.epoch:
            self._view = view
        return view

    def keyframes_since(self, t: float) -> list[VisualItem]:
        return [k for k in self.keyframes if k.t >= t]

    def distinct(self, item: VisualItem, others: list[VisualItem]) -> bool:
        return not any(self._same(item, o) for o in others)
