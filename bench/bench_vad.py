"""Phase 1 benchmark: VAD precision and endpointing quality.

Builds a ~4 minute stream of synthetic speech (3 voices, varied speaking rates) with
known ground truth: utterances separated by random gaps, some containing a deliberate
mid-sentence hesitation (must NOT end the turn), plus non-speech transients (clicks,
keyboard-like bursts) that must not start a turn. The stream is mixed with white noise at
several SNRs and processed frame by frame exactly as the server does (512-sample frames).

Compared: Silero VAD + our hysteresis endpointer vs. an adaptive energy VAD driving the
same endpointer.

    uv run python bench/bench_vad.py
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from common import save, summarize, table

from voiceagent.audio.asr import load_engine
from voiceagent.audio.vad import Endpointer, SileroVAD, VadState
from voiceagent.config import Settings
from voiceagent.dialogue.context import is_complete_utterance
from voiceagent.sim.assets import speech

SR, FRAME = 16000, 512
VOICES = ["tts/en_US-ryan-medium.onnx", "tts/en_US-amy-medium.onnx", "tts/en_US-lessac-medium.onnx"]
SENTENCES = [
    "What color is the mug I am holding?", "Can you read the text on this card?", "How many fingers am I holding up?",
    "What did I show you before this?", "Describe what you see in front of me.", "Is the light in the room on or off?",
    "Which one is bigger, the red ball or the blue box?", "What is written on the whiteboard behind me?",
    "Tell me a fun fact about the object on the table.", "Okay.", "Yes, exactly.", "Stop.",
    "Could you help me figure out what this plant is?", "Thanks, that was really helpful.",
]
SPLIT = [("So what I want to know is", "what kind of bird this is."), ("Can you tell me", "how much this costs?"),
         ("The thing I'm holding", "is it a phone or a remote?"), ("Look at this", "and tell me the brand.")]


def build_stream(seed: int = 0):
    rng = np.random.default_rng(seed)
    parts, turns, segs = [np.zeros(SR, np.float32)], [], []
    pos = SR
    items = [("plain", s) for s in SENTENCES] * 2 + [("split", s) for s in SPLIT] * 2
    rng.shuffle(items)
    for i, (kind, item) in enumerate(items):
        voice = VOICES[i % len(VOICES)]
        ls = float(rng.uniform(0.9, 1.2))
        if kind == "plain":
            sp = speech(item, voice=voice, lead_s=0, tail_s=0, length_scale=ls)
            a = sp.pcm
            segs.append((pos, pos + len(a)))
            turns.append((pos, pos + len(a), "plain"))
        else:
            s1 = speech(item[0], voice=voice, lead_s=0, tail_s=0, length_scale=ls).pcm
            s2 = speech(item[1], voice=voice, lead_s=0, tail_s=0, length_scale=ls).pcm
            gap = np.zeros(int(rng.uniform(0.25, 0.45) * SR), np.float32)  # hesitation inside one turn
            a = np.concatenate([s1, gap, s2])
            segs += [(pos, pos + len(s1)), (pos + len(s1) + len(gap), pos + len(a))]
            turns.append((pos, pos + len(a), "split"))
        parts.append(a)
        pos += len(a)
        silence = np.zeros(int(rng.uniform(0.8, 2.5) * SR), np.float32)
        if rng.random() < 0.35:  # a non-speech transient in the silence (click / keyboard burst)
            k = int(rng.integers(SR // 5, len(silence) - SR // 5))
            burst = rng.normal(0, 0.15, int(rng.uniform(0.02, 0.08) * SR)).astype(np.float32)
            burst *= np.hanning(len(burst)).astype(np.float32)
            silence[k : k + len(burst)] += burst
        parts.append(silence)
        pos += len(silence)
    x = np.concatenate(parts)
    return x, segs, turns


def energy_probs(x: np.ndarray) -> list[float]:
    """Adaptive energy VAD baseline: speech if frame energy > noise floor + 12 dB."""
    out, hist = [], []
    for i in range(0, len(x) - FRAME + 1, FRAME):
        db = 10 * np.log10(np.mean(x[i : i + FRAME] ** 2) + 1e-12)
        hist.append(db)
        floor = np.percentile(hist[-94:], 10)  # ~3 s window
        out.append(1.0 if db > floor + 12 else 0.0)
    return out


def silero_probs(x: np.ndarray, vad: SileroVAD) -> tuple[list[float], float]:
    st = vad.new_stream()
    t0 = time.perf_counter()
    p = [st(x[i : i + FRAME]) for i in range(0, len(x) - FRAME + 1, FRAME)]
    return p, (time.perf_counter() - t0) / max(1, len(p)) * 1000


def evaluate(probs, segs, turns, cfg: Settings, audio: np.ndarray | None = None, asr=None):
    """Replays the server's endpointing. With ``asr`` given, the semantic end-of-turn hint is
    applied at every pause exactly like the turn manager does (transcribe -> adjust endpoint)."""
    n = len(probs)
    truth = np.zeros(n, bool)
    for s, e in segs:
        truth[s // FRAME : (e + FRAME - 1) // FRAME] = True
    ep = Endpointer(cfg.frame_ms, cfg.vad_threshold, cfg.vad_neg_threshold, cfg.vad_min_speech_ms, cfg.vad_resume_ms,
                    cfg.speculative_silence_ms, cfg.endpoint_silence_ms, cfg.max_utterance_s)
    pred = np.zeros(n, bool)  # voiced decision (SPEECH state, hysteresis applied)
    raw = np.asarray(probs) >= cfg.vad_threshold
    detected, cur = [], None
    hints = {"complete": 0, "incomplete": 0, "unknown": 0}
    for i, p in enumerate(probs):
        t = (i + 1) * FRAME / SR
        tr = ep.update(p, t)
        if tr and tr.kind == "started":
            cur = {"start_det": t, "onset": tr.onset_t}
            ep.endpoint_ms = cfg.endpoint_silence_ms
        elif tr and tr.kind == "paused" and cur and asr is not None:
            s0 = max(0, int((cur["onset"] - cfg.preroll_ms / 1000) * SR))
            hint = is_complete_utterance(asr.transcribe(audio[s0 : int(t * SR)]))
            hints[{True: "complete", False: "incomplete", None: "unknown"}[hint]] += 1
            ep.endpoint_ms = (cfg.endpoint_silence_complete_ms if hint is True
                              else cfg.endpoint_silence_incomplete_ms if hint is False else cfg.endpoint_silence_ms)
        elif tr and tr.kind == "resumed":
            ep.endpoint_ms = cfg.endpoint_silence_ms
        elif tr and tr.kind == "ended" and cur:
            cur.update(end_det=t, last_voiced=tr.last_voiced_t)
            detected.append(cur)
            cur = None
        pred[i] = ep.state is VadState.SPEECH
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
    rtp, rfp, rfn = int(np.sum(raw & truth)), int(np.sum(raw & ~truth)), int(np.sum(~raw & truth))
    rp, rr = rtp / max(1, rtp + rfp), rtp / max(1, rtp + rfn)

    # turn-level matching
    t_turns = [(s / SR, e / SR, k) for s, e, k in turns]
    matched = {i: [] for i in range(len(t_turns))}
    false_alarms = 0
    for d in detected:
        hits = [i for i, (s, e, _) in enumerate(t_turns) if d["onset"] < e and d["end_det"] > s]
        if not hits:
            false_alarms += 1
        for i in hits:
            matched[i].append(d)
    found = sum(1 for v in matched.values() if v)
    splits = sum(1 for v in matched.values() if len(v) > 1)
    split_kind = [t_turns[i][2] for i, v in matched.items() if len(v) > 1]
    onset_lat = [(v[0]["start_det"] - t_turns[i][0]) * 1000 for i, v in matched.items() if v]
    end_lat = [(v[-1]["end_det"] - t_turns[i][1]) * 1000 for i, v in matched.items() if v]
    return {
        "raw_frame_precision": round(rp, 4), "raw_frame_recall": round(rr, 4),
        "semantic_hints": hints if asr is not None else None,
        "frame_precision": round(prec, 4), "frame_recall": round(rec, 4), "frame_f1": round(2 * prec * rec / max(1e-9, prec + rec), 4),
        "turns_true": len(t_turns), "turns_detected": len(detected), "turn_recall": round(found / len(t_turns), 4),
        "turn_false_alarms": false_alarms, "turn_splits": splits, "splits_on_hesitation_turns": split_kind.count("split"),
        "splits_on_plain_turns": split_kind.count("plain"),
        "onset_detect_latency_ms": summarize(onset_lat), "endpoint_latency_ms": summarize(end_lat),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snrs", default="clean,20,10,5")
    ap.add_argument("--no-asr-hint", action="store_true", help="fixed endpoint (skip the semantic end-of-turn hint)")
    args = ap.parse_args()
    cfg = Settings.from_env()
    asr = None if args.no_asr_hint else load_engine(cfg.asr_backend, cfg.models_dir, cfg.asr_threads)
    vad = SileroVAD(cfg.model_path(cfg.vad_model))
    print("building stream…")
    clean, segs, turns = build_stream()
    speech_power = np.mean(np.concatenate([clean[s:e] for s, e in segs]) ** 2)
    print(f"{len(clean) / SR:.0f} s audio, {len(turns)} turns ({sum(k == 'split' for *_, k in turns)} with a mid-sentence hesitation)")
    results, rows = {}, []
    rng = np.random.default_rng(1)
    for snr in args.snrs.split(","):
        if snr == "clean":
            x = clean + rng.normal(0, 1e-3, len(clean)).astype(np.float32)
        else:
            noise_p = speech_power / (10 ** (float(snr) / 10))
            x = clean + rng.normal(0, np.sqrt(noise_p), len(clean)).astype(np.float32)
        sp, ms_frame = silero_probs(x, vad)
        r_sil = evaluate(sp, segs, turns, cfg, x, asr)
        r_fix = evaluate(sp, segs, turns, cfg)
        r_en = evaluate(energy_probs(x), segs, turns, cfg)
        r_sil["ms_per_frame"] = round(ms_frame, 3)
        results[snr] = {"silero_semantic": r_sil, "silero_fixed": r_fix, "energy_fixed": r_en}
        for name, r in (("Silero + semantic endpoint", r_sil), ("Silero, fixed endpoint", r_fix), ("Energy, fixed endpoint", r_en)):
            rows.append([snr, name, r["frame_precision"], r["frame_recall"], r["frame_f1"], f"{r['turn_recall']:.2f}",
                         r["turn_false_alarms"], f"{r['splits_on_hesitation_turns']}/{r['splits_on_plain_turns']}",
                         (r["onset_detect_latency_ms"] or {}).get("p50"), (r["endpoint_latency_ms"] or {}).get("p50")])
    print(table(rows, ["SNR dB", "VAD", "frame P", "frame R", "frame F1", "turn recall", "false alarms",
                       "splits (hesit./plain)", "onset p50 ms", "endpoint p50 ms"]))
    save("vad", {"config": {k: getattr(cfg, k) for k in ("vad_threshold", "vad_neg_threshold", "vad_min_speech_ms",
                                                          "speculative_silence_ms", "endpoint_silence_ms")},
                 "stream_s": len(clean) / SR, "turns": len(turns), "results": results})


if __name__ == "__main__":
    main()
