"""Rendering layer: turns bus events into JSON messages for the client UI."""

from __future__ import annotations

from ..events import (
    AgentText,
    BargeIn,
    EventBus,
    Keyframe,
    SpeechEnded,
    SpeechStarted,
    TranscriptPartial,
    TurnFinished,
    TurnStarted,
    VadLevel,
)
from .output import Outbound


class UIForwarder:
    def __init__(self, bus: EventBus, out: Outbound):
        self.out = out
        # VAD levels are droppable (bounded queue); everything else is not
        self.q_levels = bus.subscribe(VadLevel, maxsize=4)
        self.q = bus.subscribe(SpeechStarted, SpeechEnded, TranscriptPartial, TurnStarted, AgentText, TurnFinished, BargeIn, Keyframe)

    async def run_levels(self) -> None:
        while True:
            ev: VadLevel = await self.q_levels.get()
            self.out.send_json({"type": "vad", "p": round(ev.prob, 3), "state": ev.state})

    async def run(self) -> None:
        send = self.out.send_json
        while True:
            ev = await self.q.get()
            if isinstance(ev, SpeechStarted):
                send({"type": "user_speech", "state": "start"})
            elif isinstance(ev, SpeechEnded):
                send({"type": "user_speech", "state": "end"})
            elif isinstance(ev, TranscriptPartial):
                send({"type": "transcript", "final": False, "text": ev.text})
            elif isinstance(ev, TurnStarted):
                send({"type": "transcript", "final": True, "text": ev.text, "turn_id": ev.turn_id,
                      "speculative": ev.speculative, "images": ev.n_images})
            elif isinstance(ev, AgentText):
                send({"type": "agent_text", "turn_id": ev.turn_id, "delta": ev.delta})
            elif isinstance(ev, TurnFinished):
                send({"type": "turn_metrics", "turn_id": ev.turn_id, "interrupted": ev.interrupted, "metrics": ev.metrics})
            elif isinstance(ev, BargeIn):
                send({"type": "bargein", "turn_id": ev.turn_id, "cancel_ms": round((ev.cancel_done_t - ev.detect_t) * 1000, 2)})
            elif isinstance(ev, Keyframe):
                send({"type": "keyframe", "id": ev.kf_id, "thumb": ev.thumb, "change": round(ev.change, 3),
                      "sharpness": round(ev.sharpness, 1)})
