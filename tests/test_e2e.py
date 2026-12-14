"""End-to-end tests over a real WebSocket: real VAD/ASR/TTS models, mock VLM."""

import asyncio
import json

import numpy as np
import pytest

from voiceagent.sim.assets import camera_frame, render_scene, speech
from voiceagent.sim.client import SimClient, clock

from .conftest import needs_models

pytestmark = needs_models


async def stream_camera(c: SimClient, img, fps=8):
    frames = [camera_frame(img, i / fps) for i in range(16)]  # pre-rendered: keep the loop free
    i = 0
    while True:
        await c.send_frame(frames[i % len(frames)])
        i += 1
        await asyncio.sleep(1 / fps)


async def ask(c: SimClient, text: str):
    sp = speech(text)
    nt = c.next_turn()
    u = c.mic.say(sp.pcm, sp.start, sp.end, text)
    await u.done.wait()
    obs = await asyncio.wait_for(nt, 10)
    assert await c.wait_first_audio(obs)
    return u, obs


async def test_turn_with_vision_and_speculation(agent_server):
    async with agent_server() as srv:
        c = SimClient(srv.url)
        await c.connect()
        cam = asyncio.create_task(stream_camera(c, render_scene("blue_circle")))
        await asyncio.sleep(1.2)
        u, obs = await ask(c, "What color is the circle?")
        await c.wait_turn_done(obs)
        cam.cancel()
        await c.close()
    assert "color" in obs.text.lower() and "circle" in obs.text.lower()
    assert "blue" in obs.agent_text  # mock VLM reports the dominant colour of the image it got
    m = obs.metrics
    assert m["speculative"] is True and m["images_sent"] == 1
    ttfab = (obs.t_first_audio - u.t_speech_end) * 1000
    assert 0 < ttfab < 1500, ttfab
    assert obs.samples > 0
    # the UI must learn about the turn before any of its (previously gated) text arrives
    kinds = [m["type"] for _, m in c.events if m.get("turn_id") == obs.turn_id and m["type"] in ("transcript", "agent_text")]
    assert kinds[0] == "transcript"


async def test_barge_in_cancels_generation_and_playback(agent_server, monkeypatch):
    monkeypatch.setenv("VA_MOCK_TPS", "8")  # slow generation so it is still running when we interrupt
    async with agent_server() as srv:
        c = SimClient(srv.url)
        await c.connect()
        _, obs = await ask(c, "Tell me about this room.")
        await asyncio.sleep(0.6)
        assert not obs.metrics  # still generating
        sp = speech("Stop, wait a second.")
        nt = c.next_turn()
        u = c.mic.say(sp.pcm, sp.start, sp.end)
        t_end = clock() + 3
        while not obs.interrupted and clock() < t_end:
            await asyncio.sleep(0.005)
        assert obs.interrupted, "agent was not interrupted"
        onset_to_interrupt = (obs.t_interrupt_msg - u.t_first_speech) * 1000
        await u.done.wait()
        obs2 = await asyncio.wait_for(nt, 10)
        await c.wait_turn_done(obs2)
        await c.send_json({"type": "stats"})
        await asyncio.sleep(0.2)
        stats = next(m for _, m in reversed(c.events) if m.get("type") == "stats")
        await c.close()
    assert onset_to_interrupt < 300, onset_to_interrupt
    assert obs.late_packets == 0
    assert obs.metrics and obs.metrics["interrupted"] is True
    cancel = stats["summary"]["metrics"]["bargein_detect_to_cancelled_ms"]
    assert cancel["max"] < 150
    assert "stop" in obs2.text.lower()


async def test_mid_sentence_pause_does_not_split_turn(agent_server):
    async with agent_server(endpoint_silence_ms=600, endpoint_silence_complete_ms=600) as srv:
        c = SimClient(srv.url)
        await c.connect()
        a, b = speech("What is the"), speech("colour of this box?")
        gap = np.zeros(int(0.30 * 16000), np.float32)  # a 300 ms hesitation: > speculative, < endpoint
        pcm = np.concatenate([a.pcm[: a.end + 1], gap, b.pcm[b.start :]])
        nt = c.next_turn()
        u = c.mic.say(pcm, a.start, len(pcm) - 1)
        await u.done.wait()
        obs = await asyncio.wait_for(nt, 10)
        await c.wait_turn_done(obs)
        await c.send_json({"type": "stats"})
        await asyncio.sleep(0.2)
        stats = next(m for _, m in reversed(c.events) if m.get("type") == "stats")
        await c.close()
    assert "box" in obs.text.lower() and "what" in obs.text.lower()  # one turn, full sentence
    assert len([t for t in c.turns.values() if t.text]) == 1
    assert stats["speculative_misses"] >= 1  # the speculative response at the hesitation was discarded


async def test_reconnect_resumes_conversation(agent_server):
    async with agent_server() as srv:
        c = SimClient(srv.url)
        hello = await c.connect()
        sid = hello["session_id"]
        _, obs = await ask(c, "Remember the number seven.")
        await c.wait_turn_done(obs)
        await c.close()
        c2 = SimClient(srv.url)
        hello2 = await c2.connect(session_id=sid)
        await c2.close()
    assert hello2["resumed"] is True and hello2["turns_in_history"] == 1


async def test_bursty_network_delivery(agent_server):
    """Audio arriving in bursts (jittery network) must still be endpointed correctly."""
    async with agent_server() as srv:
        c = SimClient(srv.url)
        await c.connect()
        c._tasks[1].cancel()  # stop the real-time mic; send bursts manually
        sp = speech("How many stars can you see?")
        pcm = np.concatenate([sp.pcm, np.zeros(16000, np.float32)])
        from voiceagent.transport.protocol import AUDIO_IN, pack

        frames = [pcm[i : i + 512] for i in range(0, len(pcm) - 511, 512)]
        nt = c.next_turn()
        for k in range(0, len(frames), 4):  # 4 frames (128 ms) at a time
            for j, f in enumerate(frames[k : k + 4]):
                await c.ws.send(pack(AUDIO_IN, k + j, (f * 32767).astype("<i2").tobytes()))
            await asyncio.sleep(0.128)
        obs = await asyncio.wait_for(nt, 10)
        await c.close()
    assert "stars" in obs.text.lower()
