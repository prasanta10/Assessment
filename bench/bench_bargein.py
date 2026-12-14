"""Phase 4 benchmark: barge-in (interruption) latency.

Each run: ask for a long description, wait a random 0.3-2.5 s after the agent's first
audio, then speak an interruption into the live microphone stream. Measured:

* server: VAD detection -> response task cancelled (LLM stream closed, TTS stopped)
* client: first interruption speech sample -> ``interrupt`` received (end-to-end,
  includes VAD onset confirmation) -> playback flushed (simulated speaker: instant;
  the browser reports its real AudioWorklet flush time in the UI/logs)
* late audio: packets of the cancelled turn that still arrived after the interrupt
* whether generation was still running (LLM cancel) or only playback (flush)

    uv run python bench/bench_bargein.py --runs 20
"""

from __future__ import annotations

import argparse
import asyncio
import random

from common import agent_server, health, save, summarize, table
from eval_cases import FPS

from voiceagent.sim.assets import camera_frame, render_scene, speech
from voiceagent.sim.client import SimClient, clock

LONG_ASK = "Please describe everything you can see in this picture in as much detail as you can."
INTERRUPTIONS = ["Stop.", "Wait, stop there.", "Hold on, what color is it?", "Okay, thanks, that's enough.",
                 "Sorry, quick question.", "No, no, the other one."]


async def camera(c: SimClient, frames):
    i = 0
    while True:
        await c.send_frame(frames[i % len(frames)])
        i += 1
        await asyncio.sleep(1 / FPS)


async def one_run(c: SimClient, rng: random.Random, i: int) -> dict:
    await c.reset()
    await asyncio.sleep(0.4)
    ask = speech(LONG_ASK)
    nt = c.next_turn()
    u = c.mic.say(ask.pcm, ask.start, ask.end)
    await u.done.wait()
    obs = await asyncio.wait_for(nt, 15)
    if not await c.wait_first_audio(obs, 20):
        return {"run": i, "error": "no audio"}
    delay = rng.uniform(0.3, 2.5)
    await asyncio.sleep(delay)
    text = INTERRUPTIONS[i % len(INTERRUPTIONS)]
    sp = speech(text)
    nt2 = c.next_turn()
    t_say = clock()
    u2 = c.mic.say(sp.pcm, sp.start, sp.end)
    deadline = t_say + 3
    while not obs.interrupted and clock() < deadline:
        await asyncio.sleep(0.001)
    rec = {"run": i, "interrupt_after_first_audio_s": round(delay, 2), "interruption": text}
    if not obs.interrupted:
        rec["error"] = "not interrupted" if obs.metrics is None else "answer finished before interruption"
        await u2.done.wait()
        return rec
    await u2.done.wait()
    try:
        obs2 = await asyncio.wait_for(nt2, 10)
        await c.wait_turn_done(obs2, 30)
        rec["next_turn_transcript"] = obs2.text
    except asyncio.TimeoutError:
        rec["next_turn_transcript"] = None
    await asyncio.sleep(0.3)
    rec.update(
        onset_to_interrupt_msg_ms=round((obs.t_interrupt_msg - u2.t_first_speech) * 1000, 2),
        late_packets=obs.late_packets,
        heard_s=round(c.played_samples(obs, obs.t_interrupt_msg) / c.out_rate, 2),
        audio_received_s=round(obs.samples / c.out_rate, 2),
    )
    return rec


async def main_async(args):
    with agent_server(args.url) as url:
        info = health(url)
        print(f"agent: llm={info['llm']}:{info['model']}")
        c = SimClient(url)
        await c.connect()
        frames = [camera_frame(render_scene("red_circle_blue_square"), k / FPS) for k in range(16)]
        cam = asyncio.create_task(camera(c, frames))
        rng = random.Random(0)
        recs = []
        for i in range(args.runs):
            rec = await one_run(c, rng, i)
            recs.append(rec)
            print(f"run {i:2d}: {rec.get('error') or ''} onset->interrupt {rec.get('onset_to_interrupt_msg_ms', '-')} ms, "
                  f"late packets {rec.get('late_packets', '-')}, heard {rec.get('heard_s', '-')} s")
        await c.send_json({"type": "stats"})
        await asyncio.sleep(0.5)
        stats = next(m for _, m in reversed(c.events) if m.get("type") == "stats")
        cam.cancel()
        await c.close()
    srv = stats["summary"]["metrics"]
    good = [r for r in recs if "error" not in r]
    out = {
        "label": args.label, "agent": info, "runs": len(recs), "interrupted": len(good),
        "late_packets_total": sum(r["late_packets"] for r in good),
        "client_onset_to_interrupt_ms": summarize([r["onset_to_interrupt_msg_ms"] for r in good]),
        "server_detect_to_cancelled_ms": srv.get("bargein_detect_to_cancelled_ms"),
        "server_detect_to_interrupt_queued_ms": srv.get("bargein_detect_to_interrupt_queued_ms"),
        "server_speech_onset_to_detect_ms": srv.get("speech_onset_to_detect_ms"),
        "records": recs,
    }
    rows = []
    for k, label in [("server_detect_to_cancelled_ms", "detect -> LLM+TTS cancelled (server)"),
                     ("server_detect_to_interrupt_queued_ms", "detect -> interrupt queued (server)"),
                     ("server_speech_onset_to_detect_ms", "speech onset -> VAD detect (server)"),
                     ("client_onset_to_interrupt_ms", "speech onset -> client told to stop (e2e)")]:
        s = out[k]
        if s:
            rows.append([label, s["p50"], s["p90"], s["p95"], s["max"], s["n"]])
    print("\n" + table(rows, ["barge-in latency (ms)", "p50", "p90", "p95", "max", "n"]))
    print(f"\ninterrupted {len(good)}/{len(recs)} runs, late audio packets after interrupt: {out['late_packets_total']}")
    save(f"bargein-{args.label}", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--label", default="default")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
