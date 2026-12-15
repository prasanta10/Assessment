"""Single WebSocket writer with a priority lane.

Control messages (``interrupt`` above all) always jump ahead of queued media, and an
interrupt purges every not-yet-sent audio packet of the cancelled turn, so stale
speech can never reach the speaker after a barge-in.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from collections.abc import Awaitable, Callable

from ..events import AgentAudioSent, EventBus, now
from .protocol import AUDIO_OUT, pack

log = logging.getLogger(__name__)


class Outbound:
    def __init__(self, send_bytes: Callable[[bytes], Awaitable], send_text: Callable[[str], Awaitable], bus: EventBus):
        self._send_bytes = send_bytes
        self._send_text = send_text
        self.bus = bus
        self._ctrl: deque[str] = deque()
        self._media: deque[tuple[int, int, bytes]] = deque()  # (turn_id, samples, packet)
        self._wake = asyncio.Event()
        self._seq = 0
        self.cancelled: set[int] = set()
        self.first_sent: dict[int, float] = {}
        self.samples_sent: dict[int, int] = {}
        self.closed = False
        self.bytes_out = 0

    def send_json(self, obj: dict, priority: bool = False) -> None:
        if self.closed:
            return
        msg = json.dumps(obj, separators=(",", ":"), default=str)
        (self._ctrl.appendleft if priority else self._ctrl.append)(msg)
        self._wake.set()

    def send_audio(self, turn_id: int, pcm16: bytes) -> None:
        if self.closed or turn_id in self.cancelled:
            return
        self._seq += 1
        self._media.append((turn_id, len(pcm16) // 2, pack(AUDIO_OUT, self._seq, pcm16, stream_id=turn_id, ts_ms=now() * 1000)))
        self._wake.set()

    def interrupt(self, turn_id: int, **extra) -> float:
        """Cancel a turn's audio: purge the queue and tell the client to flush. Returns time queued."""
        self.cancelled.add(turn_id)
        kept = deque(m for m in self._media if m[0] != turn_id)
        self._media = kept
        self.send_json({"type": "interrupt", "turn_id": turn_id, **extra}, priority=True)
        return now()

    def pending_media(self) -> int:
        return len(self._media)

    async def run(self) -> None:
        try:
            while True:
                if not self._ctrl and not self._media:
                    self._wake.clear()
                    await self._wake.wait()
                if self._ctrl:
                    msg = self._ctrl.popleft()
                    await self._send_text(msg)
                    self.bytes_out += len(msg)
                    continue
                turn_id, samples, pkt = self._media.popleft()
                if turn_id in self.cancelled:
                    continue
                await self._send_bytes(pkt)
                self.bytes_out += len(pkt)
                first = turn_id not in self.first_sent
                if first:
                    self.first_sent[turn_id] = now()
                self.samples_sent[turn_id] = self.samples_sent.get(turn_id, 0) + samples
                self.bus.publish(AgentAudioSent(turn_id=turn_id, samples=samples, first=first))
        finally:
            self.closed = True
