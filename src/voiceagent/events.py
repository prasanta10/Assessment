"""Typed events and a tiny asyncio pub/sub bus.

Components never call each other directly: ingestion publishes perception events,
the turn manager publishes turn/response events, and the output and metrics layers
subscribe to whatever they render or record. Each subscriber gets its own queue and
runs in its own task, so a slow consumer can never stall a producer.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)


def now() -> float:
    """Monotonic clock (seconds). All latency metrics use this single time base."""
    return time.perf_counter()


@dataclass
class Event:
    t: float = field(default_factory=now, kw_only=True)


# ---- perception ----------------------------------------------------------------
@dataclass
class SpeechStarted(Event):
    onset_t: float  # arrival time of the first speech frame
    utterance: Any = None  # audio.asr.Utterance handle (ASR snapshot/final)


@dataclass
class SpeechPaused(Event):
    """Tentative end of utterance: silence >= speculative threshold."""

    last_voiced_t: float


@dataclass
class SpeechResumed(Event):
    pass


@dataclass
class SpeechEnded(Event):
    """Confirmed end of utterance (endpoint)."""

    last_voiced_t: float
    onset_t: float
    utterance: Any = None


@dataclass
class VadLevel(Event):
    """UI meter, published every few frames (never used for decisions)."""

    prob: float
    state: str


@dataclass
class TranscriptPartial(Event):
    text: str


@dataclass
class Keyframe(Event):
    kf_id: int
    change: float
    sharpness: float
    thumb: str = ""  # base64 JPEG thumbnail for the UI


# ---- dialogue ------------------------------------------------------------------
@dataclass
class TurnStarted(Event):
    turn_id: int
    text: str
    speculative: bool
    n_images: int


@dataclass
class AgentText(Event):
    turn_id: int
    delta: str


@dataclass
class AgentAudioSent(Event):
    turn_id: int
    samples: int
    first: bool


@dataclass
class TurnFinished(Event):
    turn_id: int
    interrupted: bool
    metrics: dict[str, Any]


@dataclass
class BargeIn(Event):
    turn_id: int
    detect_t: float
    cancel_done_t: float


class EventBus:
    def __init__(self) -> None:
        self._subs: list[tuple[tuple[type, ...], asyncio.Queue]] = []

    def subscribe(self, *types: type, maxsize: int = 0) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self._subs.append((types or (Event,), q))
        return q

    def publish(self, event: Event) -> None:
        for types, q in self._subs:
            if isinstance(event, types):
                try:
                    q.put_nowait(event)
                except asyncio.QueueFull:  # a bounded subscriber is lagging: drop oldest
                    try:
                        q.get_nowait()
                        q.put_nowait(event)
                    except (asyncio.QueueEmpty, asyncio.QueueFull):
                        log.warning("dropping %s for lagging subscriber", type(event).__name__)
