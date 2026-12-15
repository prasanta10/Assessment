"""Collect results/*.json into docs/RESULTS.md (the numbers quoted in the report)."""

from __future__ import annotations

import json

from common import RESULTS, ROOT, table

OUT = ROOT / "docs" / "RESULTS.md"


def load(name):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def fmt(x, nd=0):
    if x is None:
        return "-"
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x)


def cell(correct, n):
    return f"{correct}/{n} ({100 * correct / max(1, n):.0f}%)"


def run_order(p):
    """Headline run first: idle-GPU runs, then shared-GPU runs, then the offline mock."""
    return ("mock" in p.stem, "shared" in p.stem, "8b" not in p.stem, p.stem)


def section_vad(d):
    rows = []
    for snr, r in d["results"].items():
        for key, name in (("silero_semantic", "Silero + semantic endpoint (ours)"), ("silero_fixed", "Silero, fixed endpoint"),
                          ("energy_fixed", "Energy VAD, fixed endpoint")):
            x = r[key]
            rows.append([snr, name, fmt(x["frame_precision"], 3), fmt(x["frame_recall"], 3), fmt(x["frame_f1"], 3),
                         f"{100 * x['turn_recall']:.0f}%", x["turn_false_alarms"],
                         f"{x['splits_on_hesitation_turns']}/{x['splits_on_plain_turns']}",
                         fmt((x["onset_detect_latency_ms"] or {}).get("p50")), fmt((x["endpoint_latency_ms"] or {}).get("p50"))])
    return (f"## Phase 1: VAD and endpointing\n\n{d['stream_s']:.0f} s synthetic stream, {d['turns']} turns "
            f"(8 contain a deliberate 250-450 ms hesitation), clicks/keyboard bursts in the gaps, white noise at each SNR.\n\n"
            + table(rows, ["SNR dB", "pipeline", "frame P", "frame R", "frame F1", "turn recall", "false alarms",
                           "splits (hesitation/plain)", "onset p50 ms", "end-of-turn p50 ms"]))


def section_vision(d):
    rows = []
    names = {"ours": "ours (change + settle + sharpest)", "naive-diff": "naive frame difference",
             "uniform-1": "uniform 1 fps", "all-frames": "every frame (8 fps)"}
    for k, m in d["summary"].items():
        rows.append([names.get(k, k), f"{100 * m['forwarded_ratio']:.1f}%", f"{m['tokens_per_min']:.0f}",
                     f"{100 * m['segment_recall']:.1f}%", f"{100 * m['clean_pick_rate']:.1f}%",
                     f"{m['picks_per_captured_segment']:.2f}", fmt(m["capture_latency_p50_ms"])])
    t = d["timing"]
    return (f"## Phase 2: visual frame filtering\n\n{d['frames_total']} frames from 3 synthetic sessions at {d['fps']} fps "
            f"(cuts, pans with motion blur, hand occlusion, shake, exposure drift, revisits). Tokens assume "
            f"{d['tokens_per_image']} visual tokens per 448x336 image.\n\n"
            + table(rows, ["policy", "frames forwarded", "visual tokens / min", "scene recall", "clean (non-transition) picks",
                           "picks per scene", "capture latency p50 ms"])
            + f"\n\nCost per incoming frame: {t['analyze_ms']['p50']} ms analysis (1/4-scale DCT decode + signatures) + "
              f"{t['decide_ms']['p50']} ms decision; a full decode + resize + re-encode costs {t['prepare_ms']} ms and runs only "
              f"for forwarded frames.")


def section_ttfab(d):
    s = d["stats"]
    keys = [("ttfab_client_ms", "**TTFAB, end of speech -> first audio byte (client, exact)**"),
            ("ttfab_from_endpoint_ms", "TTFAB after end-of-turn decision (server)"),
            ("endpoint_wait_ms", "end-of-turn wait (VAD silence)"), ("asr_ms", "ASR (Moonshine, CPU)"),
            ("llm_ttft_ms", "VLM time to first token"), ("first_chunk_text_ms", "first clause tokens"),
            ("tts_first_ms", "TTS first clause (Piper, CPU)"),
            ("audio_ready_vs_endpoint_ms", "audio ready relative to endpoint (negative = hidden by speculation)"),
            ("image_tokens_est", "visual tokens sent per turn (est.)"), ("prompt_tokens", "prompt tokens (server-reported)"),
            ("cached_tokens", "prefix-cached prompt tokens")]
    rows = [[label, *(fmt(s[k][q], 1) for q in ("p50", "p90", "p95", "mean", "min", "max")), s[k]["n"]]
            for k, label in keys if s.get(k)]
    acc = ", ".join(f"{k} {v['correct']}/{v['n']}" for k, v in d["accuracy"].items())
    a = d["agent"]
    mock = a["llm"] == "mock"
    return (f"## Phase 3: pipelined TTFAB and visual-verbal accuracy ({d['label']})\n\n"
            f"VLM `{a['llm']}:{a['model'] or 'dominant-colour'}`, ASR `{a['asr']}`, TTS `{a['tts']}`; {d['turns']} turns "
            f"({d['repeat']} repetitions of {len(set(r['case'] for r in d['records']))} cases, 2 user voices), "
            f"{d['failed_turns']} failed.\n\n"
            + table(rows, ["metric (ms unless noted)", "p50", "p90", "p95", "mean", "min", "max", "n"])
            + f"\n\n- TTFAB < 500 ms in **{100 * d['ttfab_under_500ms']:.1f}%** of turns"
              + ("\n- accuracy: not applicable (the offline mock only reports the dominant colour; it exists to "
                 "reproduce the pipeline latency without a GPU, with a fixed ~120 ms first-token time)" if mock else
                 f"\n- visual-verbal accuracy **{100 * d['accuracy_overall']:.1f}%** ({acc})")
            +
              f"\n- ASR word error rate on the questions {100 * d['asr_wer']:.1f}%"
              f"\n- turns answered from a speculative start: {100 * d['speculative_rate']:.0f}%"
              f"\n- WebSocket RTT under load p50 {d['ws_rtt_ms']['p50']} ms")


def section_models(runs):
    """Side-by-side comparison of every real-VLM TTFAB run (same cases, same client, same agent host)."""
    rows = []
    for d in runs:
        s, acc = d["stats"], d["accuracy"]
        core = [v for k, v in acc.items() if k != "hard"]
        hard = acc.get("hard")
        rows.append([f"`{d['agent']['model'].split('/')[-1]}`", "shared, co-tenant at 100 %" if "shared" in d["label"] else "idle",
                     d["turns"], fmt(s["ttfab_client_ms"]["p50"]), fmt(s["ttfab_client_ms"]["p95"]),
                     f"{100 * d['ttfab_under_500ms']:.1f}%", fmt(s["llm_ttft_ms"]["p50"]),
                     fmt((s.get("cached_tokens") or {}).get("p50")), fmt((s.get("prompt_tokens") or {}).get("p50")),
                     cell(sum(v["correct"] for v in core), sum(v["n"] for v in core)),
                     cell(hard["correct"], hard["n"]) if hard else "not run"])
    return ("## VLM comparison\n\nSame benchmark client, agent host, prompts and cases; only the VLM (and the GPU load) "
            "differs. The hard set (small text, analog clock, counting with distractors, spatial relations, arithmetic, a "
            "false premise, a scene that survives only as a caption) was added after the core set saturated.\n\n"
            + table(rows, ["VLM", "GPU", "turns", "TTFAB p50 ms", "TTFAB p95 ms", "TTFAB < 500 ms", "VLM TTFT p50 ms",
                           "cached prompt tokens p50", "prompt tokens p50", "accuracy, core set", "accuracy, hard set"]))


def section_bargein(d):
    rows = []
    for k, label in [("server_detect_to_cancelled_ms", "VAD detect -> VLM stream + TTS cancelled (server)"),
                     ("server_detect_to_interrupt_queued_ms", "VAD detect -> interrupt queued to client"),
                     ("server_speech_onset_to_detect_ms", "user speech onset -> VAD barge-in detect"),
                     ("client_onset_to_interrupt_ms", "**user speech onset -> client stops playback (end to end)**")]:
        x = d.get(k)
        if x:
            rows.append([label, fmt(x["p50"], 1), fmt(x["p90"], 1), fmt(x["p95"], 1), fmt(x["max"], 1), x["n"]])
    return (f"## Phase 4: barge-in ({d['label']})\n\nVLM `{d['agent']['llm']}:{d['agent']['model'] or 'dominant-colour'}`; interrupted "
            f"{d['interrupted']}/{d['runs']} long answers at a random 0.3-2.5 s after the first audio.\n\n"
            + table(rows, ["barge-in latency", "p50 ms", "p90 ms", "p95 ms", "max ms", "n"])
            + f"\n\nAudio packets of a cancelled turn delivered after its interrupt: **{d['late_packets_total']}**.")


def main():
    parts = ["# Benchmark results\n\nGenerated by `make report` from `results/*.json`. "
             "Agent host: " + (load("vad") or {}).get("machine", {}).get("cpu", "?") + ".\n"]
    if (d := load("vad")):
        parts.append(section_vad(d))
    if (d := load("vision")):
        parts.append(section_vision(d))
    ttfab = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("ttfab-*.json"), key=run_order)]
    real = [d for d in ttfab if d["agent"]["llm"] != "mock"]
    if len(real) > 1:
        parts.append(section_models(real))
    for d in ttfab:
        parts.append(section_ttfab(d))
    for p in sorted(RESULTS.glob("bargein-*.json"), key=run_order):
        parts.append(section_bargein(json.loads(p.read_text())))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n\n".join(parts) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
