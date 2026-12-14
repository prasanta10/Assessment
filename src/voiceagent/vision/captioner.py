"""Background keyframe captioning -> compact text "visual timeline".

Old scenes leave the prompt as images but survive as one-line captions, so the agent
can still answer "what did I show you before?" while the context stays bounded.
Captioning only runs while nobody is talking and is cancelled the moment the user
starts speaking, so it never competes with a live turn.
"""

from __future__ import annotations

import asyncio
import logging

from ..events import EventBus, Keyframe
from ..llm.base import ImagePart, VLMBackend

log = logging.getLogger(__name__)


class Captioner:
    def __init__(self, llm: VLMBackend, vision, activity, bus: EventBus, out=None, timeout_s: float = 6.0):
        self.llm = llm
        self.vision = vision
        self.activity = activity
        self.out = out
        self.timeout_s = timeout_s
        self.q = bus.subscribe(Keyframe)
        self.done = 0
        self.aborted = 0

    async def run(self) -> None:
        while True:
            ev: Keyframe = await self.q.get()
            # newer keyframes supersede queued ones only if the buffer evicted them
            item = next((k for k in self.vision.keyframes if k.id == ev.kf_id), None)
            if item is None or item.caption:
                continue
            for _ in range(200):  # wait (up to ~40 s) for a quiet moment
                if self.activity.idle:
                    break
                await asyncio.sleep(0.2)
            else:
                continue
            task = asyncio.create_task(self.llm.caption(ImagePart(item.id, item.jpeg, item.w, item.h)))
            try:
                while not task.done():
                    await asyncio.wait({task}, timeout=0.05)
                    if not self.activity.idle:
                        task.cancel()
                        self.aborted += 1
                        break
                if task.cancelled():
                    continue
                caption = task.result()
                item.caption = caption[:120] if caption else None
                self.done += 1
                if self.out is not None and item.caption:
                    self.out.send_json({"type": "caption", "id": item.id, "text": item.caption})
            except Exception as e:
                log.debug("caption failed: %s", e)
            finally:
                if not task.done():
                    task.cancel()
