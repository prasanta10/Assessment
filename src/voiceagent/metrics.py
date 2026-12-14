"""Per-turn latency timeline, JSONL persistence and summary statistics."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def ms(a: float | None, b: float | None) -> float | None:
    if not a or not b:
        return None
    return round((b - a) * 1000.0, 2)


@dataclass
class TurnMetrics:
    turn_id: int
    session_id: str
    t: dict[str, float] = field(default_factory=dict)  # monotonic timestamps (s)
    info: dict[str, Any] = field(default_factory=dict)

    def mark(self, name: str, at: float | None = None) -> None:
        if name not in self.t:
            from .events import now

            self.t[name] = at if at is not None else now()

    def derived(self) -> dict[str, float | None]:
        t = self.t.get
        return {
            # headline: user stops speaking -> first agent audio leaves the server
            "ttfab_from_speech_end_ms": ms(t("last_voiced"), t("first_audio_sent")),
            # system latency after the end-of-turn decision
            "ttfab_from_endpoint_ms": ms(t("endpoint"), t("first_audio_sent")),
            "endpoint_wait_ms": ms(t("last_voiced"), t("endpoint")),
            "asr_ms": ms(t("asr_start"), t("asr_done")),
            "llm_ttft_ms": ms(t("llm_request"), t("llm_first_token")),
            "first_chunk_text_ms": ms(t("llm_first_token"), t("first_chunk")),
            "tts_first_ms": ms(t("first_chunk"), t("tts_first_done")),
            "pipeline_start_to_audio_ready_ms": ms(t("response_start"), t("tts_first_done")),
            # negative = first audio was synthesised before the endpoint (speculation hid it all)
            "audio_ready_vs_endpoint_ms": ms(t("endpoint"), t("tts_first_done")),
            "bargein_detect_to_cancelled_ms": ms(t("bargein_detect"), t("bargein_cancelled")),
            "bargein_detect_to_interrupt_sent_ms": ms(t("bargein_detect"), t("interrupt_sent")),
        }

    def record(self) -> dict[str, Any]:
        return {"turn_id": self.turn_id, "session_id": self.session_id, **self.info, **self.derived()}


def summarize(values: list[float]) -> dict[str, float] | None:
    v = sorted(x for x in values if x is not None)
    if not v:
        return None

    def pct(p: float) -> float:
        k = (len(v) - 1) * p
        lo, hi = int(k), min(int(k) + 1, len(v) - 1)
        return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 2)

    return {
        "n": len(v),
        "mean": round(statistics.fmean(v), 2),
        "p50": pct(0.5),
        "p90": pct(0.9),
        "p95": pct(0.95),
        "min": round(v[0], 2),
        "max": round(v[-1], 2),
    }


class MetricsStore:
    def __init__(self, runs_dir: str | Path):
        self.dir = Path(runs_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"turns-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        self.records: list[dict[str, Any]] = []

    def add(self, rec: dict[str, Any]) -> None:
        self.records.append(rec)
        with self.path.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def summary(self) -> dict[str, Any]:
        keys = sorted({k for r in self.records for k, v in r.items() if k.endswith("_ms") and isinstance(v, (int, float))})
        turns = [r for r in self.records if r.get("kind") == "turn"]
        return {
            "turns": len(turns),
            "interrupted": sum(1 for r in turns if r.get("interrupted")),
            "speculative_hits": sum(1 for r in turns if r.get("speculative")),
            "metrics": {k: summarize([r.get(k) for r in self.records]) for k in keys},
            "log": str(self.path),
        }
