#!/usr/bin/env python3
"""Headless-Chrome end-to-end check of the *browser* client (web/app.js + AudioWorklets).

Chrome is started with a fake microphone (a WAV with a spoken question) and a fake
camera (a Y4M clip of a test scene). The script clicks Start through the DevTools
protocol, waits, and asserts that the page shows the user's transcript, the agent's
reply, keyframes, and that agent audio was pushed into the playback worklet.

    uv run python scripts/browser_e2e.py                         # spawns a mock-VLM agent
    uv run python scripts/browser_e2e.py --chrome "flatpak run com.google.Chrome"
    uv run python scripts/browser_e2e.py --llm openai --screenshot docs/ui.png   # real VLM from .env
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np
import websockets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "src"))

from common import agent_server, free_port  # noqa: E402
from voiceagent.sim.assets import render_scene, speech  # noqa: E402

QUESTION = "What color is the circle?"
INTERRUPTION = "Stop, wait a second."


def make_media(d: Path, bargein: bool = False) -> tuple[Path, Path]:
    sp = speech(QUESTION, lead_s=3.0, tail_s=4.5 if bargein else 25.0)
    pcm = sp.pcm
    if bargein:  # interrupt while the (slow, long) mock answer is still playing
        pcm = np.concatenate([pcm, speech(INTERRUPTION, lead_s=0.0, tail_s=20.0).pcm])
    wav = d / "mic.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((pcm * 32767).astype("<i2").tobytes())
    png = d / "scene.png"
    render_scene("red_circle_blue_square").save(png)
    y4m = d / "cam.y4m"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(png), "-t", "6", "-r", "10",
                    "-pix_fmt", "yuv420p", str(y4m)], check=True)
    return wav, y4m


async def cdp(app_url: str, http_port: int, seconds: float, bargein: bool = False,
              screenshot: str | None = None, size: tuple[int, int] = (1600, 900)) -> dict:
    targets = json.load(urllib.request.urlopen(f"http://127.0.0.1:{http_port}/json"))
    page = next(t for t in targets if t["type"] == "page")
    msgs, console = 0, []
    async with websockets.connect(page["webSocketDebuggerUrl"], max_size=None) as ws:
        async def call(method, **params):
            nonlocal msgs
            msgs += 1
            mid = msgs
            await ws.send(json.dumps({"id": mid, "method": method, "params": params}))
            while True:
                m = json.loads(await ws.recv())
                if m.get("method") in ("Runtime.consoleAPICalled", "Runtime.exceptionThrown"):
                    console.append(m)
                if m.get("id") == mid:
                    return m.get("result", {})

        async def js(expr):
            r = await call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
            return r.get("result", {}).get("value")

        await call("Runtime.enable")
        await call("Emulation.setDeviceMetricsOverride", width=size[0], height=size[1], deviceScaleFactor=1, mobile=False)
        await call("Page.navigate", url=app_url)
        for _ in range(100):
            if await js("location.href.startsWith('http') && document.readyState === 'complete'"):
                break
            await asyncio.sleep(0.1)
        probe = await js("JSON.stringify({start: typeof start, S: typeof S, md: !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia), secure: window.isSecureContext, aw: typeof AudioWorkletNode})")
        print("page probe:", probe)
        await js("document.getElementById('start').click(), true")
        t_end = time.time() + seconds
        state = {}
        while time.time() < t_end:
            await asyncio.sleep(1.0)
            state = await js("""({
                status: document.getElementById('status').textContent,
                log: document.getElementById('log').innerText,
                keyframes: document.querySelectorAll('#keyframes figure').length,
                ttfab: document.getElementById('last-ttfab').textContent,
                stats: document.getElementById('stats').innerText,
                capRate: S.capCtx && S.capCtx.sampleRate, playRate: S.playCtx && S.playCtx.sampleRate,
                sentAudio: S.seqA, sentVideo: S.seqV
            })""") or {}
            done = "barge-in" in state.get("log", "") and "Client flush" in state.get("stats", "") if bargein \
                else ("Agent" in state.get("log", "") or state.get("ttfab", "–") != "–")
            if done:
                await asyncio.sleep(3)
                state = await js("({log: document.getElementById('log').innerText, keyframes: document.querySelectorAll('#keyframes figure').length, ttfab: document.getElementById('last-ttfab').textContent, stats: document.getElementById('stats').innerText, sentAudio: S.seqA, sentVideo: S.seqV, capRate: S.capCtx.sampleRate, playRate: S.playCtx.sampleRate})")
                break
        if screenshot:
            shot = await call("Page.captureScreenshot", format="png")
            Path(screenshot).write_bytes(base64.b64decode(shot["data"]))
            print(f"screenshot saved to {screenshot}")
    errors = [c for c in console if c.get("method") == "Runtime.exceptionThrown"
              or c["params"].get("type") == "error"]
    return {"state": state, "errors": [json.dumps(e["params"])[:300] for e in errors]}


async def main_async(args):
    d = Path(args.tmp) if args.tmp else Path(tempfile.mkdtemp(prefix="va-browser-"))
    d.mkdir(parents=True, exist_ok=True)
    if True:
        wav, y4m = make_media(d, args.bargein)
        env = {"VA_LLM_BACKEND": args.llm, "VA_VISION_CAPTIONS": "0"}
        if args.bargein:
            env["VA_MOCK_TPS"] = "6"  # long, slow answer so the interruption lands mid-playback
        with agent_server(args.url, env) as url:
            http = url.replace("ws://", "http://").rsplit("/ws", 1)[0]
            port = free_port()
            chrome = shlex.split(args.chrome)
            if chrome[:2] == ["flatpak", "run"]:
                chrome = chrome[:2] + [f"--filesystem={d}"] + chrome[2:]
            prof = d / "profile"
            cmd = chrome + [
                "--headless=new", f"--remote-debugging-port={port}", f"--user-data-dir={prof}",
                "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
                f"--use-file-for-fake-audio-capture={wav}", f"--use-file-for-fake-video-capture={y4m}",
                "--autoplay-policy=no-user-gesture-required", "--no-first-run", "--no-default-browser-check",
                "about:blank",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                for _ in range(60):
                    try:
                        urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=1)
                        break
                    except OSError:
                        time.sleep(0.5)
                size = tuple(int(x) for x in args.size.lower().split("x"))
                res = await cdp(f"{http}/", port, args.seconds, args.bargein, args.screenshot, size)
            finally:
                try:  # the flatpak/bwrap wrapper does not forward SIGTERM: ask Chrome itself to exit
                    ver = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=2))
                    async with websockets.connect(ver["webSocketDebuggerUrl"]) as bws:
                        await bws.send(json.dumps({"id": 1, "method": "Browser.close"}))
                except Exception:
                    pass
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
    st = res["state"]
    print(json.dumps(res, indent=2))
    ok = ("circle" in st.get("log", "").lower() and st.get("keyframes", 0) >= 1 and st.get("ttfab", "–") != "–"
          and not res["errors"])
    if args.bargein:
        ok = ok and "barge-in" in st.get("log", "")
        for line in st.get("stats", "").splitlines():
            if line.startswith(("Barge-in cancel", "Client flush")):
                print("browser:", line)
    print("\nBROWSER E2E:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", default=os.environ.get("CHROME", "google-chrome"))
    ap.add_argument("--url", help="use an already running agent")
    ap.add_argument("--llm", default="mock")
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--tmp", default=None, help="directory for the fake media (must be readable by Chrome)")
    ap.add_argument("--bargein", action="store_true", help="also interrupt the agent mid-answer and report the worklet flush time")
    ap.add_argument("--screenshot", help="save a PNG of the page at the end of the run")
    ap.add_argument("--size", default="1600x900", help="viewport for the run, WIDTHxHEIGHT")
    sys.exit(asyncio.run(main_async(ap.parse_args())))


if __name__ == "__main__":
    main()
