"""Deterministic offline VLM for tests, CI and demos without a GPU or API key.

It answers with the dominant colour of the latest image, streamed at a configurable
time-to-first-token and token rate, so the full pipeline (chunking, TTS, barge-in,
metrics) can be exercised end-to-end.
"""

from __future__ import annotations

import asyncio
import io
import os
from collections.abc import AsyncIterator

import numpy as np
from PIL import Image

from .base import ImagePart, LLMRequest, StreamStats

COLORS = {
    "red": (220, 40, 40), "green": (40, 170, 60), "blue": (40, 80, 220), "yellow": (235, 210, 40),
    "orange": (240, 140, 30), "purple": (140, 60, 170), "white": (240, 240, 240), "black": (20, 20, 20),
    "gray": (128, 128, 128), "brown": (120, 80, 40), "pink": (240, 150, 190),
}


def dominant_color(jpeg: bytes) -> str:
    im = Image.open(io.BytesIO(jpeg)).convert("RGB").resize((32, 24))
    px = np.asarray(im, dtype=np.float32).reshape(-1, 3)
    sat = px.max(1) - px.min(1)
    if (sat > 60).sum() > 20:  # prefer saturated pixels (the "object" over the background)
        px = px[sat > 60]
    names = list(COLORS)
    ref = np.array([COLORS[c] for c in names], dtype=np.float32)
    nearest = np.argmin(((px[:, None, :] - ref[None]) ** 2).sum(-1), axis=1)
    return names[int(np.bincount(nearest, minlength=len(names)).argmax())]


def _now() -> float:
    from ..events import now

    return now()


class MockBackend:
    name = "mock"
    model = "dominant-colour"  # what it "sees": the dominant colour of the latest image
    supports_prewarm = False

    def __init__(self, ttft_ms: float | None = None, tokens_per_s: float | None = None):
        self.ttft = (ttft_ms if ttft_ms is not None else float(os.environ.get("VA_MOCK_TTFT_MS", "120"))) / 1000
        self.tps = tokens_per_s if tokens_per_s is not None else float(os.environ.get("VA_MOCK_TPS", "60"))

    def _answer(self, req: LLMRequest) -> str:
        last = req.messages[-1]
        imgs = [p for m in req.messages for p in m.parts if isinstance(p, ImagePart)]
        q = next((p for p in reversed(last.parts) if isinstance(p, str)), "").strip().rstrip("?.!")
        if imgs:
            color = dominant_color(imgs[-1].jpeg)
            return f"I can see something mostly {color} in front of you. You asked: {q}. Is there anything else you want to know about it?"
        return f"I can't see the camera right now, but you asked: {q}. Could you show it to me?"

    async def stream(self, req: LLMRequest, stats: StreamStats) -> AsyncIterator[str]:
        stats.t_request = _now()
        await asyncio.sleep(self.ttft)
        words = self._answer(req).split(" ")
        for i, w in enumerate(words):
            if i == 0:
                stats.t_first_token = _now()
            else:
                await asyncio.sleep(1.0 / self.tps)
            yield (w if i == 0 else " " + w)
        stats.completion_tokens = len(words)
        stats.stop_reason = "stop"
        stats.t_done = _now()

    async def prewarm(self, req: LLMRequest) -> None:
        return None

    async def caption(self, image: ImagePart) -> str:
        return f"a mostly {dominant_color(image.jpeg)} scene"

    async def warmup(self) -> None:
        return None

    async def ping(self) -> None:
        return None

    async def aclose(self) -> None:
        return None
