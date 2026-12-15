"""Fast unit tests: no models, no network."""

import asyncio

import numpy as np
import pytest

from voiceagent.audio.asr import clean_transcript
from voiceagent.audio.vad import Endpointer
from voiceagent.dialogue.chunker import SpeechChunker, sanitize
from voiceagent.dialogue.context import Conversation, Turn, is_complete_utterance
from voiceagent.llm.base import ImagePart
from voiceagent.metrics import summarize
from voiceagent.sim.assets import camera_frame, render_scene
from voiceagent.transport.protocol import AUDIO_IN, HEADER_SIZE, pack, unpack
from voiceagent.vision.frame_filter import FrameFilter, analyze


# ---------------------------------------------------------------- protocol
def test_protocol_roundtrip():
    payload = (np.arange(512, dtype="<i2")).tobytes()
    buf = pack(AUDIO_IN, 7, payload, stream_id=3, ts_ms=1234.5)
    assert len(buf) == HEADER_SIZE + len(payload)
    p = unpack(buf)
    assert (p.kind, p.seq, p.stream_id, p.ts_ms) == (AUDIO_IN, 7, 3, 1234.5)
    assert bytes(p.payload) == payload
    with pytest.raises(ValueError):
        unpack(b"\x01\x00")


# ---------------------------------------------------------------- endpointing
def run_ep(ep, probs, frame_s=0.032):
    out = []
    for i, p in enumerate(probs):
        tr = ep.update(p, (i + 1) * frame_s)
        if tr:
            out.append((tr.kind, i))
    return out


def test_endpointer_full_cycle():
    ep = Endpointer(min_speech_ms=96, speculative_ms=128, endpoint_ms=320)
    probs = [0.0] * 5 + [0.9] * 20 + [0.05] * 15
    ev = run_ep(ep, probs)
    kinds = [k for k, _ in ev]
    assert kinds == ["started", "paused", "ended"]
    started = dict(ev)["started"]
    assert started == 5 + 2  # third consecutive speech frame confirms onset
    assert ep.onset_t == pytest.approx(5 * 0.032)  # onset is back-dated to the first speech frame
    assert dict(ev)["paused"] == 25 + 3  # 4 silent frames ~ 128 ms
    assert dict(ev)["ended"] == 25 + 9  # 10 silent frames ~ 320 ms


def test_endpointer_resume_cancels_pause():
    ep = Endpointer(min_speech_ms=64, speculative_ms=128, endpoint_ms=480, resume_ms=64)
    probs = [0.9] * 10 + [0.0] * 6 + [0.9] * 3 + [0.0] * 20
    kinds = [k for k, _ in run_ep(ep, probs)]
    assert kinds == ["started", "paused", "resumed", "paused", "ended"]


def test_endpointer_ignores_blips():
    ep = Endpointer(min_speech_ms=96)
    probs = [0.0, 0.9, 0.0, 0.9, 0.9, 0.0, 0.0]  # never 3 in a row
    assert run_ep(ep, probs) == []


def test_endpointer_hysteresis_keeps_speech():
    ep = Endpointer(threshold=0.5, neg_threshold=0.35, min_speech_ms=64, speculative_ms=128)
    probs = [0.9] * 5 + [0.4] * 10 + [0.0] * 5  # 0.4 is above the negative threshold
    ev = run_ep(ep, probs)
    assert [k for k, _ in ev] == ["started", "paused"]
    assert dict(ev)["paused"] == 15 + 3


def test_endpoint_ms_can_shrink_mid_pause():
    ep = Endpointer(min_speech_ms=64, speculative_ms=64, endpoint_ms=1000)
    run_ep(ep, [0.9] * 5 + [0.0] * 4)
    ep.endpoint_ms = 128  # turn manager decided the sentence sounds complete
    tr = ep.update(0.0, 1.0)
    assert tr and tr.kind == "ended"


# ---------------------------------------------------------------- ASR cleanup
def test_clean_transcript_collapses_loops():
    loop = "What colors the mug I am holding? What colors the mug I am holding? What colors the mug I"
    assert clean_transcript(loop, 2.0) == "What colors the mug I am holding?"
    assert clean_transcript("bye bye", 1.0) == "bye bye"
    assert clean_transcript("no no no no no no", 1.0) == "no"
    assert clean_transcript("Describe what you see in front of me.", 2.0) == "Describe what you see in front of me."


# ---------------------------------------------------------------- chunking
def feed_all(ch, text, step=3):
    out = []
    for i in range(0, len(text), step):
        out += ch.feed(text[i : i + step])
    return out + ch.flush()


def test_chunker_first_chunk_is_early():
    ch = SpeechChunker(first_max_words=5, max_words=24)
    chunks = feed_all(ch, "The circle is red, and the square next to it is blue. It sits on a grey table.")
    assert chunks[0] == "The circle is red,"
    assert chunks[1] == "and the square next to it is blue."
    assert chunks[-1] == "It sits on a grey table."


def test_chunker_caps_first_chunk_without_punctuation():
    ch = SpeechChunker(first_max_words=5)
    chunks = feed_all(ch, "I can see a person holding a bright red coffee mug near the window")
    assert chunks[0] == "I can see a person"
    assert " ".join(chunks) == "I can see a person holding a bright red coffee mug near the window"


def test_chunker_keeps_decimals_and_abbreviations():
    ch = SpeechChunker(first_max_words=20)
    chunks = feed_all(ch, "Dr. Smith measured 3.5 metres. That is long.")
    assert chunks[0] == "Dr. Smith measured 3.5 metres."


def test_sanitize_strips_markdown():
    assert sanitize("**Bold** and `code` 😀 see https://x.y/z") == "Bold and code see a link"
    assert sanitize("- item one\n- item two") == "item one item two"


# ---------------------------------------------------------------- context
def test_conversation_bounds_images_and_marks_interruptions():
    conv = Conversation(history_image_turns=1)

    def img(i: int) -> ImagePart:
        return ImagePart(i, b"jpeg", 448, 336)

    t1 = Turn(1, "what is this?", images=[("Camera now:", img(1))], assistant_text="A red mug.")
    t2 = Turn(2, "and now?", images=[("Camera now:", img(2))], assistant_text="A blue box sitting", interrupted=True)
    conv.commit(t1)
    conv.commit(t2)
    req = conv.request(Turn(3, "thanks", images=[("Camera now:", None)]), 100, 0.3)
    imgs = [p for m in req.messages for p in m.parts if isinstance(p, ImagePart)]
    assert [i.id for i in imgs] == [2]  # only the last turn keeps its image
    assert req.messages[3].parts == ["A blue box sitting (interrupted)"]
    assert "unchanged" in req.messages[-1].parts[0]
    assert conv.history_image_ids() == {2}


def test_completeness_hint():
    assert is_complete_utterance("What color is this?") is True
    assert is_complete_utterance("Look at this.") is None  # short fragment: often a prelude
    assert is_complete_utterance("Can you tell me what the") is False
    assert is_complete_utterance("So what I want to know is,") is False
    assert is_complete_utterance("show me the um") is False
    assert is_complete_utterance("tell me about it") is True  # a request, even without punctuation
    # live ASR often drops punctuation on short questions; these are finished, not dangling
    assert is_complete_utterance("What's up?") is True
    assert is_complete_utterance("What is this") is True
    assert is_complete_utterance("Can you read what is written here") is True
    assert is_complete_utterance("What color is") is False
    assert is_complete_utterance("Can you tell me") is False  # "tell me ..." usually continues
    assert is_complete_utterance("Can you listen to me") is True
    assert is_complete_utterance("Look at this") is False  # a statement prelude keeps the long wait
    assert is_complete_utterance("What?") is None
    assert is_complete_utterance("Hello.") is True and is_complete_utterance("thank you") is True
    assert is_complete_utterance("Hello,") is False and is_complete_utterance("Okay.") is None


def test_summarize_percentiles():
    s = summarize([float(x) for x in range(1, 101)])
    assert s["n"] == 100 and s["p50"] == pytest.approx(50.5) and s["max"] == 100


# ---------------------------------------------------------------- vision
def test_frame_filter_commits_on_settled_scene_change():
    a, b = render_scene("red_circle_blue_square"), render_scene("three_stars")
    ff = FrameFilter()
    commits = []
    fps = 8
    for i in range(40):
        t = i / fps
        img, blur, shift = (a, 0, (0, 0)) if t < 2.5 else (b, 0, (0, 0))
        if 2.5 <= t < 3.0:  # camera panning onto the new scene: displacement + motion blur
            img, blur, shift = (b, 6, (240 * (3.0 - t), 0))
        kf = ff.step(analyze(camera_frame(img, t, blur=blur, shift=shift), t))
        if kf is not None:
            commits.append(round(kf.t, 3))
    assert len(commits) == 2, commits
    assert commits[0] < 0.5 and 3.0 <= commits[1] < 3.6


def test_frame_filter_ignores_lighting_drift_and_noise():
    a = render_scene("green_triangle")
    ff = FrameFilter()
    commits = 0
    for i in range(80):
        t = i / 8
        brightness = 0.8 + 0.4 * (i / 80)  # slow auto-exposure drift
        if ff.step(analyze(camera_frame(a, t, brightness=brightness, noise=4), t)) is not None:
            commits += 1
    assert commits == 1


async def test_vision_reset_discards_inflight_state():
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    from voiceagent.config import Settings
    from voiceagent.events import EventBus, now
    from voiceagent.vision.pipeline import VisionPipeline

    vp = VisionPipeline(Settings(), EventBus(), ThreadPoolExecutor(1))
    task = asyncio.create_task(vp.run())
    img = render_scene("blue_circle")
    for i in range(6):
        vp.submit(now(), camera_frame(img, i / 8))
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.3)
    assert len(vp.keyframes) == 1
    vp.reset()
    assert not vp.keyframes and vp.filter.key is None and vp._view is None
    heart = render_scene("purple_heart")
    for i in range(6):
        vp.submit(now(), camera_frame(heart, i / 8))
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.3)
    task.cancel()
    # only the post-reset scene is remembered
    assert len(vp.keyframes) == 1 and vp.keyframes[0].t > 0


async def test_turn_is_recorded_after_released_audio_is_sent():
    """A speculative answer can finish before its turn is confirmed. Its held audio leaves the
    outbound writer only after open_gate(), so the turn must be recorded after that first packet
    (otherwise its TTFAB is missing)."""
    from voiceagent.dialogue.turn_manager import TurnManager

    order = []

    class Resp:
        spoken = [("Red.", 4000)]
        cancelled = False
        first_audio_sent = asyncio.Event()

        async def wait(self):
            return None

    class Manager:
        def _finalize(self, resp, interrupted):
            order.append("recorded")

    resp = Resp()

    async def outbound_sends_first_packet():
        await asyncio.sleep(0.05)
        order.append("first packet sent")
        resp.first_audio_sent.set()

    sender = asyncio.create_task(outbound_sends_first_packet())
    await TurnManager._track(Manager(), resp)
    await sender
    assert order == ["first packet sent", "recorded"]
