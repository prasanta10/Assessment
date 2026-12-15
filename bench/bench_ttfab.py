"""Phase 3 benchmark: pipelined time-to-first-audio-byte + visual-verbal accuracy.

For every case: reset the conversation, stream the case's camera timeline at 8 fps, speak
the question into a continuous (real-time) microphone stream, and measure on the client:

    TTFAB = first agent audio byte received  -  last speech sample of the question

Client and server run as separate processes on one host and share CLOCK_MONOTONIC, so
the number is exact and includes VAD endpointing, ASR, the VLM, TTS and the transport.
The server's per-stage breakdown and the answer's correctness are recorded too.

    uv run python bench/bench_ttfab.py --repeat 3                    # spawns the agent (uses .env)
    uv run python bench/bench_ttfab.py --url ws://host:8080/ws       # existing agent
    VA_LLM_BACKEND=mock uv run python bench/bench_ttfab.py --label mock
"""

from __future__ import annotations

import argparse
import asyncio
import re

import numpy as np

from common import agent_server, health, save, summarize, table
from eval_cases import CASES, FPS, grade, render_timeline
from voiceagent.sim.assets import speech
from voiceagent.sim.client import SimClient, clock

USER_VOICES = ["tts/en_US-ryan-medium.onnx", "tts/en_US-amy-medium.onnx"]


def wer(ref: str, hyp: str) -> tuple[int, int]:
    r = re.sub(r"[^a-z0-9' ]", " ", ref.lower()).split()
    h = re.sub(r"[^a-z0-9' ]", " ", hyp.lower()).split()
    d = np.zeros((len(r) + 1, len(h) + 1), int)
    d[:, 0], d[0, :] = range(len(r) + 1), range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return int(d[-1, -1]), len(r)


async def play_camera(c: SimClient, frames: list[bytes]):
    t0 = clock()
    for i, f in enumerate(frames):
        delay = t0 + i / FPS - clock()
        if delay > 0:
            await asyncio.sleep(delay)
        await c.send_frame(f)
    while True:  # keep the last frame alive if the turn runs long
        await asyncio.sleep(1 / FPS)
        await c.send_frame(frames[-1])


async def run_case(c: SimClient, case, voice: str, seed: int) -> dict:
    await c.reset()
    await asyncio.sleep(0.3)
    frames, ask_at = render_timeline(case, seed=seed)
    sp = speech(case.question, voice=voice)
    cam = asyncio.create_task(play_camera(c, frames))
    t_cam = clock()
    await asyncio.sleep(max(0.0, ask_at - (clock() - t_cam)))
    nt = c.next_turn()
    u = c.mic.say(sp.pcm, sp.start, sp.end, case.question)
    rec = {"case": case.name, "kind": case.kind, "question": case.question, "voice": voice.split("/")[-1]}
    try:
        await u.done.wait()
        obs = await asyncio.wait_for(nt, 15)
        if not await c.wait_first_audio(obs, timeout=20):
            raise TimeoutError("no audio")
        await c.wait_turn_done(obs, timeout=45)
    except TimeoutError as e:
        cam.cancel()
        rec["error"] = repr(e)
        return rec
    finally:
        cam.cancel()
    m = obs.metrics or {}
    e, n = wer(case.question, obs.text)
    rec.update(
        transcript=obs.text, answer=obs.agent_text, correct=grade(obs.agent_text, case.expect),
        ttfab_client_ms=round((obs.t_first_audio - u.t_speech_end) * 1000, 2),
        wer_errors=e, wer_words=n, speculative=obs.speculative,
        **{k: m.get(k) for k in ("ttfab_from_speech_end_ms", "ttfab_from_endpoint_ms", "endpoint_wait_ms", "asr_ms",
                                 "llm_ttft_ms", "first_chunk_text_ms", "tts_first_ms", "audio_ready_vs_endpoint_ms",
                                 "pipeline_start_to_audio_ready_ms", "images_sent", "image_tokens_est",
                                 "images_reused_from_history", "prompt_tokens", "cached_tokens", "completion_tokens",
                                 "endpoint_hint")},
        llm_error=m.get("error"),
    )
    return rec


async def main_async(args):
    env = {}
    with agent_server(args.url, env) as url:
        info = health(url)
        print(f"agent: llm={info['llm']}:{info['model']} asr={info['asr']} tts={info['tts']}")
        c = SimClient(url)
        await c.connect()
        # warm-up turn (first request pays one-off costs: CUDA graphs, connection, caches)
        await run_case(c, CASES[0], USER_VOICES[0], seed=99)
        cases = [x for x in CASES if not args.cases or x.name in args.cases.split(",")]
        recs = []
        for r in range(args.repeat):
            for i, case in enumerate(cases):
                voice = USER_VOICES[(i + r) % len(USER_VOICES)]
                rec = await run_case(c, case, voice, seed=r)
                rec["run"] = r
                recs.append(rec)
                ok = "ok " if rec.get("correct") else "ERR" if "error" in rec else "no "
                print(f"[{r}] {case.name:16s} TTFAB {rec.get('ttfab_client_ms', float('nan')):7.1f} ms  "
                      f"VLM {rec.get('llm_ttft_ms') or 0:6.1f}  {ok} | {rec.get('transcript', '')!r} -> {rec.get('answer', rec.get('error', ''))[:90]!r}")
        # transport RTT under load
        rtts = []
        def pongs() -> int:
            return sum(1 for _, m in c.events if m.get("type") == "pong")

        for _ in range(20):
            t0, n0 = clock(), pongs()
            await c.send_json({"type": "ping", "t": t0})
            while pongs() == n0 and clock() - t0 < 2:
                await asyncio.sleep(0.001)
            rtts.append((clock() - t0) * 1000)
        await c.close()
    good = [r for r in recs if "error" not in r]
    keys = ["ttfab_client_ms", "ttfab_from_speech_end_ms", "ttfab_from_endpoint_ms", "endpoint_wait_ms", "asr_ms",
            "llm_ttft_ms", "first_chunk_text_ms", "tts_first_ms", "audio_ready_vs_endpoint_ms", "image_tokens_est",
            "prompt_tokens", "cached_tokens"]
    stats = {k: summarize([r.get(k) for r in good if r.get(k) is not None]) for k in keys}
    acc = {kind: (sum(r["correct"] for r in good if r["kind"] == kind), sum(1 for r in good if r["kind"] == kind))
           for kind in sorted({r["kind"] for r in good})}
    errs = sum(r["wer_errors"] for r in good)
    words = sum(r["wer_words"] for r in good)
    t = [r["ttfab_client_ms"] for r in good]
    out = {
        "label": args.label, "agent": info, "repeat": args.repeat, "turns": len(recs), "failed_turns": len(recs) - len(good),
        "ttfab_under_500ms": round(sum(x < 500 for x in t) / max(1, len(t)), 4),
        "accuracy": {k: {"correct": a, "n": n, "rate": round(a / max(1, n), 4)} for k, (a, n) in acc.items()},
        "accuracy_overall": round(sum(r["correct"] for r in good) / max(1, len(good)), 4),
        "asr_wer": round(errs / max(1, words), 4), "speculative_rate": round(sum(bool(r["speculative"]) for r in good) / max(1, len(good)), 4),
        "ws_rtt_ms": summarize(rtts), "stats": stats, "records": recs,
    }
    rows = [[k, *(stats[k][q] if stats[k] else "-" for q in ("p50", "p90", "p95", "mean", "min", "max"))] for k in keys if stats[k]]
    print("\n" + table(rows, ["metric (ms / tokens)", "p50", "p90", "p95", "mean", "min", "max"]))
    print(f"\nTTFAB < 500 ms in {100 * out['ttfab_under_500ms']:.1f}% of {len(t)} turns | accuracy {100 * out['accuracy_overall']:.1f}% "
          f"{ {k: f'{v[0]}/{v[1]}' for k, v in acc.items()} } | ASR WER {100 * out['asr_wer']:.1f}% | "
          f"speculative {100 * out['speculative_rate']:.0f}% | WS RTT p50 {out['ws_rtt_ms']['p50']} ms")
    save(f"ttfab-{args.label}", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="existing agent ws:// URL (default: spawn one using .env)")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--cases", help="comma-separated case names")
    ap.add_argument("--label", default="default")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
