"""Record a scripted simulation session and render it as an MP4 demo video.

The script exercises every phase: continuous camera + mic streaming, VAD/endpointing,
keyframe selection across camera pans, visual questions, a temporal question that needs
keyframe memory, and a barge-in on a long answer. Everything shown in the video (text,
latencies, keyframes, audio) is what the client actually sent and received.

    uv run python bench/render_demo.py --out docs/demo-simulation.mp4
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import subprocess
import tempfile
import textwrap
import wave
from pathlib import Path

import numpy as np
import soxr
from common import ROOT, agent_server, health
from eval_cases import FPS, image_for
from PIL import Image, ImageDraw, ImageFont

from voiceagent.sim.assets import camera_frame, speech
from voiceagent.sim.client import SimClient, clock

W, H, VFPS = 1280, 720, 25
SCRIPT = [
    # (scene shown, seconds to show before speaking, user line, interrupt after first audio [s] or None, interruption)
    ("red_circle_blue_square", 2.5, "What color is the circle?", None, None),
    ("text_open", 2.5, "Can you read this sign for me?", None, None),
    ("photo:chelsea.png", 2.5, "What animal is this? Describe it in detail.", 2.2, "Stop. What did I show you before the cat?"),
]


def font(size, bold=False):
    for n in (("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


async def record(url: str) -> dict:
    c = SimClient(url, keep_audio=True)
    await c.connect()
    await c.reset()
    c.mic.record = True
    t0 = clock()
    sent_frames: list[tuple[float, bytes]] = []
    state = {"img": image_for(SCRIPT[0][0]), "pan": None}

    async def cam():
        k = 0
        while True:
            t = clock()
            if state["pan"] is not None:
                prev, nxt, start = state["pan"]
                frac = (t - start) / 0.7
                if frac >= 1:
                    state["pan"] = None
                    img, kw = nxt, {}
                else:
                    src, off = (prev, -640 * frac * 2) if frac < 0.5 else (nxt, 640 * (1 - frac) * 2)
                    img, kw = src, {"blur": 6, "shift": (off, 0)}
            else:
                img, kw = state["img"], {}
            jpeg = await asyncio.to_thread(camera_frame, img, k / FPS, 0, 1.5, 3.0, **kw)
            sent_frames.append((clock(), jpeg))
            await c.send_frame(jpeg)
            k += 1
            await asyncio.sleep(max(0, (k / FPS) - (clock() - t0)))

    cam_task = asyncio.create_task(cam())
    turns = []
    for i, (scene, wait_s, line, interrupt_after, interruption) in enumerate(SCRIPT):
        if i > 0:
            nxt = image_for(scene)
            state["pan"] = (state["img"], nxt, clock())
            state["img"] = nxt
        await asyncio.sleep(wait_s)
        sp = speech(line)
        nt = c.next_turn()
        u = c.mic.say(sp.pcm, sp.start, sp.end, line)
        await u.done.wait()
        obs = await asyncio.wait_for(nt, 15)
        await c.wait_first_audio(obs, 20)
        turns.append({"user": line, "t_speech_end": u.t_speech_end, "turn": obs.turn_id})
        if interrupt_after:
            await asyncio.sleep(interrupt_after)
            sp2 = speech(interruption)
            nt2 = c.next_turn()
            u2 = c.mic.say(sp2.pcm, sp2.start, sp2.end, interruption)
            await u2.done.wait()
            obs2 = await asyncio.wait_for(nt2, 15)
            await c.wait_first_audio(obs2, 20)
            turns.append({"user": interruption, "t_speech_end": u2.t_speech_end, "turn": obs2.turn_id,
                          "t_first_speech": u2.t_first_speech})
            await c.wait_turn_done(obs2, 40)
        else:
            await c.wait_turn_done(obs, 40)
        await asyncio.sleep(0.8)
    await asyncio.sleep(0.5)
    cam_task.cancel()
    t_end = clock()
    await c.close()
    return {"t0": t0, "t_end": t_end, "frames": sent_frames, "mic": c.mic.recording, "events": c.events,
            "turns": turns, "obs": c.turns, "out_rate": c.out_rate, "keyframes": c.keyframes}


def build_audio(rec: dict) -> tuple[np.ndarray, int]:
    sr = rec["out_rate"]
    dur = rec["t_end"] - rec["t0"]
    track = np.zeros(int(dur * sr) + sr, np.float32)
    mic = rec["mic"]
    if mic:
        m = np.concatenate([f for _, f in mic])
        m = soxr.resample(m, 16000, sr).astype(np.float32)
        start = int((mic[0][0] - 512 / 16000 - rec["t0"]) * sr)
        track[max(0, start) : max(0, start) + len(m)] += m[: len(track) - max(0, start)] * 0.9
    for obs in rec["obs"].values():
        if not obs.chunks:
            continue
        pcm = np.concatenate([p for _, p in obs.chunks]).astype(np.float32) / 32768
        if obs.interrupted and obs.t_interrupt_msg:
            pcm = pcm[: int((obs.t_interrupt_msg - obs.t_first_audio) * sr)]
        s = int((obs.t_first_audio - rec["t0"]) * sr)
        n = min(len(pcm), len(track) - s)
        track[s : s + n] += pcm[:n]
    return np.clip(track, -1, 1), sr


def render(rec: dict, out: Path, label: str) -> None:
    t0, dur = rec["t0"], rec["t_end"] - rec["t0"]
    frames = [(t - t0, j) for t, j in rec["frames"]]
    events = [(t - t0, m) for t, m in rec["events"]]
    obs = rec["obs"]
    f_title, f_txt, f_small, f_big = font(22, True), font(17), font(14), font(30, True)
    kf_imgs = {}
    for t, m in rec["keyframes"]:
        kf_imgs[m["id"]] = (t - t0, Image.open(io.BytesIO(__import__("base64").b64decode(m["thumb"]))).convert("RGB").resize((112, 84)))
    audio, sr = build_audio(rec)
    tmp = Path(tempfile.mkdtemp())
    wav = tmp / "a.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((audio * 32767).astype("<i2").tobytes())
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(VFPS), "-i", "-", "-i", str(wav), "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", str(out)], stdin=subprocess.PIPE)
    fi = 0
    cur = None
    for n in range(int(dur * VFPS)):
        t = n / VFPS
        while fi < len(frames) and frames[fi][0] <= t:
            cur = frames[fi][1]
            fi += 1
        im = Image.new("RGB", (W, H), (17, 19, 24))
        d = ImageDraw.Draw(im)
        d.text((24, 18), "Real-time multimodal voice agent: simulated session", font=f_title, fill=(235, 237, 242))
        d.text((24, 48), label, font=f_small, fill=(150, 160, 180))
        if cur:
            cam = Image.open(io.BytesIO(cur)).convert("RGB").resize((560, 420))
            im.paste(cam, (24, 80))
        # VAD + speaking state
        vad = next((m for tt, m in reversed(events) if tt <= t and m.get("type") == "vad"), None)
        state = vad["state"] if vad else "silence"
        col = {"speech": (71, 205, 137), "paused": (253, 176, 34)}.get(state, (110, 118, 135))
        d.rounded_rectangle([24, 510, 584, 540], 8, fill=(30, 34, 44))
        if vad:
            d.rounded_rectangle([24, 510, 24 + int(560 * vad["p"]), 540], 8, fill=(59, 91, 219))
        d.text((34, 515), f"mic VAD: {state}", font=f_small, fill=col)
        speaking = any(o.t_first_audio and o.t_first_audio - t0 <= t <= (
            (o.t_interrupt_msg - t0) if o.interrupted and o.t_interrupt_msg else (o.t_first_audio - t0 + o.samples / rec["out_rate"]))
            for o in obs.values())
        if speaking:
            d.rounded_rectangle([420, 90, 574, 118], 12, fill=(59, 91, 219))
            d.text((432, 94), "agent speaking", font=f_small, fill=(255, 255, 255))
        for o in obs.values():
            if o.interrupted and o.t_interrupt_msg and 0 <= t - (o.t_interrupt_msg - t0) < 1.2:
                d.rounded_rectangle([34, 90, 330, 124], 12, fill=(196, 50, 10))
                m = o.metrics or {}
                d.text((46, 96), "BARGE-IN: agent stopped", font=f_txt, fill=(255, 255, 255))
        # keyframe strip
        d.text((24, 552), "keyframes kept by the visual filter", font=f_small, fill=(150, 160, 180))
        shown = [img for (tk, img) in kf_imgs.values() if tk <= t][-5:]
        for k, img in enumerate(shown):
            im.paste(img, (24 + k * 116, 574))
        # conversation panel
        x0, y = 612, 80
        d.rounded_rectangle([x0, 80, W - 24, H - 24], 12, fill=(26, 29, 37))
        lines = []
        for tt, m in events:
            if tt > t:
                break
            if m.get("type") == "transcript" and m.get("final"):
                lines.append(["you", m["text"], m["turn_id"]])
                lines.append(["agent", "", m["turn_id"]])
            elif m.get("type") == "agent_text":
                for ln in reversed(lines):
                    if ln[0] == "agent" and ln[2] == m["turn_id"]:
                        ln[1] += m["delta"]
                        break
        y = 96
        blocks = []
        for who, text, tid in lines:
            o = obs.get(tid)
            wrapped = textwrap.wrap(text, 52) or [""]
            meta = ""
            if who == "agent" and o and o.metrics and o.t_first_audio and (o.t_first_audio - t0) <= t:
                mm = o.metrics
                turn = next((x for x in rec["turns"] if x["turn"] == tid), None)
                ttfab = (o.t_first_audio - turn["t_speech_end"]) * 1000 if turn else None
                meta = f"TTFAB {ttfab:.0f} ms  |  VLM first token {mm.get('llm_ttft_ms') or 0:.0f} ms  |  TTS {mm.get('tts_first_ms') or 0:.0f} ms"
                if o.interrupted:
                    meta += "  |  interrupted"
            blocks.append((who, wrapped, meta))
        total = sum(len(b[1]) * 22 + (20 if b[2] else 0) + 16 for b in blocks)
        y = 96 - max(0, total - (H - 140))
        for who, wrapped, meta in blocks:
            colr = (170, 185, 255) if who == "you" else (230, 232, 238)
            if y > 60:
                d.text((x0 + 16, y), "You" if who == "you" else "Agent", font=font(14, True), fill=(140, 150, 170))
            y += 18
            for ln in wrapped:
                if y > 80:
                    d.text((x0 + 16, y), ln, font=f_txt, fill=colr)
                y += 22
            if meta:
                if y > 80:
                    d.text((x0 + 16, y), meta, font=f_small, fill=(71, 205, 137))
                y += 20
            y += 10
        d.text((W - 150, H - 50), f"t = {t:5.1f} s", font=f_small, fill=(120, 130, 150))
        ff.stdin.write(im.tobytes())
    ff.stdin.close()
    ff.wait()


async def main_async(args):
    with agent_server(args.url) as url:
        info = health(url)
        label = f"VLM: {info['llm']}:{info['model']}  |  ASR: {info['asr']}  |  TTS: {info['tts']}  |  audio = user mic + agent speech as received"
        rec = await record(url)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    render(rec, out, label)
    summary = []
    for x in rec["turns"]:
        o = rec["obs"][x["turn"]]
        summary.append({"user": x["user"], "asr": o.text, "agent": o.agent_text, "interrupted": o.interrupted,
                        "ttfab_ms": round((o.t_first_audio - x["t_speech_end"]) * 1000, 1)})
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--out", default=str(ROOT / "docs" / "demo-simulation.mp4"))
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
