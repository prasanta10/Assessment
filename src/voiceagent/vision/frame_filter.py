"""Cheap per-frame analysis and keyframe selection.

Cost cascade (per incoming camera frame):

1. **DCT-domain decode** at 1/4 scale (libjpeg IDCT scaling via PIL ``draft``), YCbCr:
   ~0.4 ms for a 640x480 JPEG instead of a full decode.
2. Signatures from that small image: a 64x48 **z-normalised luma thumbnail**
   (illumination invariant), a 64-bit **dHash**, an 8x6 **chroma grid** (catches colour
   changes that luma misses: a red mug swapped for a blue one), and **Laplacian
   variance** (sharpness).
3. Decision logic only. Full-resolution decode, resize and re-encode happen solely for
   the few frames that become keyframes or are attached to a prompt.

Scene comparison is **shift tolerant** (minimum over +-1 thumbnail pixel, ~+-10 px at
640 wide), so hand-held jitter does not look like a scene change.

Keyframe policy: commit when the scene *changed* relative to the last keyframe (for
``stable_frames`` consecutive frames) **and** the camera has *settled* (low
frame-to-frame motion); the sharpest frame of the settled run is chosen. If the camera
never settles, the sharpest frame of the last 0.5 s is committed after a timeout; slow
drift is caught by a periodic refresh.

Thresholds were calibrated on synthetic camera streams (see ``bench/bench_vision.py``):
same-scene aligned z-MAD p95 ~0.2, different-scene p5 ~0.38; chroma same p95 ~3.7,
different min ~8.
"""

from __future__ import annotations

import io
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

THUMB_W, THUMB_H = 64, 48
CHROMA_W, CHROMA_H = 8, 6


@dataclass(eq=False)
class FrameAnalysis:
    t: float
    jpeg: bytes
    z: np.ndarray  # 48x64 z-normalised luma thumbnail
    dhash: int
    chroma: np.ndarray  # 6x8x2 mean Cb/Cr
    sharpness: float
    src_size: tuple[int, int]
    motion: float = 0.0  # vs previous frame
    change: float = 0.0  # vs current keyframe (aligned z-MAD)
    hash_dist: int = 0
    chroma_dist: float = 0.0
    stable: bool = False
    extra: dict = field(default_factory=dict)


def _dhash(gray: Image.Image) -> int:
    small = np.asarray(gray.resize((9, 8), Image.Resampling.BOX), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def zmad(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference of z-normalised thumbnails (motion between consecutive frames)."""
    return float(np.mean(np.abs(a - b)))


def zmad_aligned(a: np.ndarray, b: np.ndarray, r: int = 1) -> float:
    """Shift-tolerant z-MAD: best match over +-r thumbnail pixels (camera shake)."""
    h, w = a.shape
    core = a[r : h - r, r : w - r]
    best = np.inf
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            best = min(best, float(np.mean(np.abs(core - b[r + dy : h - r + dy, r + dx : w - r + dx]))))
    return best


def chroma_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def analyze(jpeg: bytes, t: float = 0.0) -> FrameAnalysis:
    im = Image.open(io.BytesIO(jpeg))
    src = im.size
    im.draft("YCbCr", (src[0] // 4, src[1] // 4))  # decode at 1/4 size in the DCT domain
    ycc = np.asarray(im.convert("YCbCr"), dtype=np.float32)
    y = ycc[..., 0]
    g = y * (1.0 / 255.0)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    sharp = float(lap.var() * 1e4)
    gray = Image.fromarray(y.astype(np.uint8), "L")
    th = np.asarray(gray.resize((THUMB_W, THUMB_H), Image.Resampling.BOX), dtype=np.float32)
    z = (th - th.mean()) / (th.std() + 4.0)  # +4 keeps flat frames from amplifying noise
    hh, ww = ycc.shape[0] // CHROMA_H * CHROMA_H, ycc.shape[1] // CHROMA_W * CHROMA_W
    c = ycc[:hh, :ww, 1:].reshape(CHROMA_H, hh // CHROMA_H, CHROMA_W, ww // CHROMA_W, 2).mean(axis=(1, 3))
    return FrameAnalysis(t=t, jpeg=jpeg, z=z, dhash=_dhash(gray), chroma=c, sharpness=sharp, src_size=src)


@dataclass
class SceneThresholds:
    change: float = 0.33  # aligned z-MAD
    hash: int = 18  # dHash bits (of 64)
    chroma: float = 7.0  # mean |dCbCr| over the 8x6 grid
    same_change: float = 0.20  # below all three "same" limits = perceptually identical
    same_hash: int = 18  # dHash is noisy on smooth regions: loose sanity bound only
    same_chroma: float = 4.5

    def is_change(self, z: float, hd: int, c: float, scale: float = 1.0) -> bool:
        zt, ht, ct = self.change * scale, self.hash * scale, self.chroma * scale
        return z >= zt or hd >= ht or c >= ct or (z >= 0.7 * zt and hd >= 0.67 * ht)

    def is_same(self, z: float, hd: int, c: float) -> bool:
        return z < self.same_change and hd <= self.same_hash and c < self.same_chroma


def compare(a, b, th: SceneThresholds) -> tuple[float, int, float]:
    """(aligned z-MAD, dHash distance, chroma distance) between two analysed frames/items."""
    return zmad_aligned(a.z, b.z), hamming(a.dhash, b.dhash), chroma_dist(a.chroma, b.chroma)


class FrameFilter:
    def __init__(
        self,
        thresholds: SceneThresholds | None = None,
        motion_threshold: float = 0.25,
        stable_frames: int = 2,
        refresh_s: float = 20.0,
        max_unstable_s: float = 1.5,
        history_s: float = 1.5,
    ):
        self.th = thresholds or SceneThresholds()
        self.motion_threshold = motion_threshold
        self.stable_frames = stable_frames
        self.refresh_s = refresh_s
        self.max_unstable_s = max_unstable_s
        self.history_s = history_s
        self.key: FrameAnalysis | None = None
        self.prev: FrameAnalysis | None = None
        self.stable_run: list[FrameAnalysis] = []
        self.unstable_since: float | None = None
        self.recent: deque[FrameAnalysis] = deque()
        self.changed_run = 0

    def differs(self, a, b, scale: float = 1.0) -> bool:
        return self.th.is_change(*compare(a, b, self.th), scale=scale)

    def step(self, a: FrameAnalysis) -> FrameAnalysis | None:
        """Feed one analysed frame; returns the frame to commit as a keyframe, if any."""
        a.motion = zmad(a.z, self.prev.z) if self.prev is not None else 0.0
        self.prev = a
        self.recent.append(a)
        while self.recent and a.t - self.recent[0].t > self.history_s:
            self.recent.popleft()

        a.stable = a.motion < self.motion_threshold
        if a.stable:
            self.stable_run.append(a)
            if len(self.stable_run) > 30:
                self.stable_run.pop(0)
            self.unstable_since = None
        else:
            self.stable_run.clear()
            if self.unstable_since is None:
                self.unstable_since = a.t

        settled = len(self.stable_run) >= self.stable_frames
        if self.key is None:
            return self._commit(self._sharpest(self.stable_run)) if settled else None

        a.change, a.hash_dist, a.chroma_dist = compare(a, self.key, self.th)
        raw_change = self.th.is_change(a.change, a.hash_dist, a.chroma_dist)
        # sensor noise can push a single frame over the line; a real change persists
        self.changed_run = self.changed_run + 1 if raw_change else 0
        changed = self.changed_run >= self.stable_frames

        if changed and settled:
            return self._commit(self._sharpest(self.stable_run[-8:]))
        if raw_change and self.unstable_since is not None and a.t - self.unstable_since >= self.max_unstable_s:
            cand = self._sharpest([f for f in self.recent if a.t - f.t <= 0.5])
            self.unstable_since = a.t  # at most one forced keyframe per timeout window
            if cand is not None and self.differs(cand, self.key):
                return self._commit(cand)
        if not raw_change and settled and a.t - self.key.t >= self.refresh_s and self.differs(a, self.key, scale=0.5):
            return self._commit(self._sharpest(self.stable_run[-8:]))
        return None

    def best_recent(self, window_s: float = 0.6) -> FrameAnalysis | None:
        """Sharpest recent frame, preferring the current settled run (for 'what's in view now')."""
        if not self.recent:
            return None
        t_last = self.recent[-1].t
        if len(self.stable_run) >= self.stable_frames:
            return self._sharpest([f for f in self.stable_run if t_last - f.t <= window_s] or self.stable_run[-1:])
        return self._sharpest([f for f in self.recent if t_last - f.t <= window_s])

    @staticmethod
    def _sharpest(frames: list[FrameAnalysis]) -> FrameAnalysis | None:
        return max(frames, key=lambda f: f.sharpness) if frames else None

    def _commit(self, f: FrameAnalysis | None) -> FrameAnalysis | None:
        if f is not None:
            self.key = f
            self.changed_run = 0
        return f
