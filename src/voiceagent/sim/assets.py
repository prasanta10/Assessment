"""Reproducible test assets: synthetic speech and camera scenes.

Speech is synthesised with a Piper voice that differs from the agent's voice, resampled
to 16 kHz, and padded with silence; the exact speech start/end sample indices are known,
which is what makes the TTFAB measurement exact.
"""

from __future__ import annotations

import io
import math
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import soxr
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..config import Settings

USER_VOICE = "tts/en_US-ryan-medium.onnx"


@dataclass
class Speech:
    text: str
    pcm: np.ndarray  # float32 16 kHz
    start: int  # first speech sample
    end: int  # last speech sample

    @property
    def duration_s(self) -> float:
        return (self.end - self.start) / 16000


@lru_cache(maxsize=4)
def _voice(path: str):
    from piper_tts import PiperVoice

    return PiperVoice.load(path)


def speech(text: str, voice: str = USER_VOICE, lead_s: float = 0.25, tail_s: float = 0.05, length_scale: float = 1.0,
           models_dir: str | None = None) -> Speech:
    from piper_tts import SynthesisConfig

    md = Path(models_dir or Settings().models_dir)
    v = _voice(str(md / voice))
    chunks = list(v.synthesize(text, SynthesisConfig(length_scale=length_scale)))
    a = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
    a = soxr.resample(a, chunks[0].sample_rate, 16000).astype(np.float32)
    a *= 0.5 / max(1e-6, float(np.abs(a).max()))  # normalise to -6 dBFS
    above = np.flatnonzero(np.abs(a) > 0.01)
    a = a[above[0] : above[-1] + 1]
    lead, tail = int(lead_s * 16000), int(tail_s * 16000)
    pcm = np.concatenate([np.zeros(lead, np.float32), a, np.zeros(tail, np.float32)])
    return Speech(text, pcm, lead, lead + len(a) - 1)


# --------------------------------------------------------------------------- scenes
def _font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "Arial Bold.ttf", "FreeSansBold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _star(cx, cy, r):
    pts = []
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.45
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    return pts


def _background(draw: ImageDraw.ImageDraw, w: int, h: int, seed: int):
    rng = np.random.default_rng(seed)
    base = tuple(int(x) for x in rng.integers(180, 225, 3))
    draw.rectangle([0, 0, w, h], fill=base)
    for _ in range(14):  # mild texture so frames are not trivially flat
        x, y = rng.integers(0, w), rng.integers(0, h)
        c = tuple(int(v) for v in np.clip(np.array(base) + rng.integers(-18, 18, 3), 0, 255))
        draw.ellipse([x - 60, y - 40, x + 60, y + 40], fill=c)


def render_scene(name: str, w: int = 640, h: int = 480) -> Image.Image:
    """Synthetic scenes with an unambiguous answer (used for the accuracy eval and vision bench)."""
    im = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(im)
    seed = zlib.crc32(name.encode()) if not name.startswith("scene") else int(name[5:] or 0)
    _background(d, w, h, seed)
    if name == "red_circle_blue_square":
        d.ellipse([110, 150, 290, 330], fill=(215, 30, 35))
        d.rectangle([370, 160, 530, 320], fill=(35, 70, 210))
    elif name == "text_open":
        d.rounded_rectangle([90, 150, 550, 330], 18, fill=(250, 250, 245), outline=(30, 30, 30), width=6)
        d.text((320, 240), "OPEN 24 HOURS", fill=(200, 20, 20), font=_font(52), anchor="mm")
    elif name == "three_stars":
        for cx in (160, 320, 480):
            d.polygon(_star(cx, 240, 80), fill=(240, 200, 20), outline=(120, 90, 0))
    elif name == "green_triangle":
        d.polygon([(320, 110), (480, 370), (160, 370)], fill=(30, 160, 60))
    elif name == "number_42":
        d.text((320, 240), "42", fill=(20, 20, 20), font=_font(220), anchor="mm")
    elif name == "arrow_left":
        d.polygon([(120, 240), (300, 110), (300, 190), (520, 190), (520, 290), (300, 290), (300, 370)], fill=(20, 20, 20))
    elif name == "word_banana":
        d.rounded_rectangle([110, 170, 530, 310], 20, fill=(250, 225, 60))
        d.text((320, 240), "BANANA", fill=(40, 30, 10), font=_font(80), anchor="mm")
    elif name == "orange_square":
        d.rectangle([220, 140, 420, 340], fill=(245, 130, 20))
    elif name == "blue_circle":
        d.ellipse([220, 140, 420, 340], fill=(30, 70, 220))
    elif name == "purple_heart":
        d.ellipse([200, 150, 320, 270], fill=(130, 40, 170))
        d.ellipse([320, 150, 440, 270], fill=(130, 40, 170))
        d.polygon([(205, 235), (435, 235), (320, 380)], fill=(130, 40, 170))
    # ---- harder scenes: small text, analog clock, counting with distractors, relations
    elif name == "room_note":
        d.rounded_rectangle([70, 130, 570, 350], 14, fill=(252, 250, 238), outline=(70, 70, 70), width=3)
        for y, line in ((185, "Team meeting moved to"), (240, "room 214 at 3:15 pm."), (295, "Bring the slides.")):
            d.text((320, y), line, fill=(30, 30, 30), font=_font(30), anchor="mm")
    elif name == "clock_730":
        cx, cy, r = 320, 240, 180
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(250, 250, 250), outline=(30, 30, 30), width=8)
        for h in range(1, 13):
            a = 2 * math.pi * h / 12
            d.text((cx + (r - 38) * math.sin(a), cy - (r - 38) * math.cos(a)), str(h), fill=(20, 20, 20),
                   font=_font(30), anchor="mm")
        for pos, length, width in ((7.5, 95, 14), (6.0, 150, 7)):  # hour hand at 7:30, minute hand at :30
            a = 2 * math.pi * pos / 12
            d.line([(cx, cy), (cx + length * math.sin(a), cy - length * math.cos(a))], fill=(20, 20, 20), width=width)
        d.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], fill=(20, 20, 20))
    elif name == "circles_and_squares":
        cols = [(215, 40, 40), (40, 90, 210), (30, 160, 70), (240, 190, 20), (150, 60, 180), (250, 130, 30), (30, 170, 180)]
        spots = [(95, 150), (215, 120), (335, 170), (460, 125), (560, 190), (120, 330), (250, 300), (380, 350),
                 (500, 320), (580, 400)]
        kinds = "ccscscccsc"  # 7 circles, 3 squares
        for i, ((x, y), k) in enumerate(zip(spots, kinds, strict=True)):
            c = cols[i % len(cols)]
            (d.ellipse if k == "c" else d.rectangle)([x - 40, y - 40, x + 40, y + 40], fill=c)
    elif name == "shapes_row":
        d.rectangle([70, 170, 210, 310], fill=(35, 70, 210))
        d.ellipse([250, 170, 390, 310], fill=(240, 200, 20))
        d.polygon([(500, 165), (580, 310), (420, 310)], fill=(215, 30, 35))
    elif name == "circle_sizes":
        d.ellipse([60, 180, 200, 320], fill=(35, 70, 210))      # medium blue
        d.ellipse([260, 210, 340, 290], fill=(215, 30, 35))     # small red
        d.ellipse([370, 100, 610, 340], fill=(30, 160, 60))     # large green
    elif name == "sum_card":
        d.rounded_rectangle([100, 160, 540, 320], 18, fill=(250, 250, 245), outline=(30, 30, 30), width=5)
        d.text((320, 240), "38 + 47 = ?", fill=(20, 20, 20), font=_font(72), anchor="mm")
    elif name == "blank":
        pass  # background only: the honest answer is that there is nothing written
    elif name.startswith("scene"):  # generic random scenes for the vision benchmark
        rng = np.random.default_rng(seed + 7)
        for _ in range(int(rng.integers(2, 5))):
            kind = rng.integers(0, 3)
            col = tuple(int(x) for x in rng.integers(20, 235, 3))
            x, y, r = int(rng.integers(100, 540)), int(rng.integers(100, 380)), int(rng.integers(50, 110))
            if kind == 0:
                d.ellipse([x - r, y - r, x + r, y + r], fill=col)
            elif kind == 1:
                d.rectangle([x - r, y - r, x + r, y + r], fill=col)
            else:
                d.polygon(_star(x, y, r), fill=col)
        d.text((40, 40), f"#{seed}", fill=(10, 10, 10), font=_font(40))
    else:
        raise KeyError(name)
    return im


def load_photo(name: str, models_dir: str | None = None) -> Image.Image:
    p = Path(models_dir or Settings().models_dir) / "photos" / name
    return Image.open(p).convert("RGB").resize((640, 480))


def camera_frame(img: Image.Image, t: float, seed: int = 0, jitter_px: float = 1.5, noise: float = 3.0,
                 blur: float = 0.0, brightness: float = 1.0, quality: int = 75, shift: tuple[float, float] = (0, 0)) -> bytes:
    """Simulate a webcam frame: hand-held jitter, pan offset, sensor noise, motion blur, exposure."""
    rng = np.random.default_rng(int(t * 1000) + seed)
    dx, dy = rng.normal(0, jitter_px, 2) + np.asarray(shift, dtype=float)
    fr = img.transform(img.size, Image.Transform.AFFINE, (1, 0, dx, 0, 1, dy), resample=Image.Resampling.BILINEAR)
    if blur > 0:
        fr = fr.filter(ImageFilter.BoxBlur(blur))
    a = np.asarray(fr, dtype=np.float32) * brightness
    a += rng.normal(0, noise, a.shape)
    fr = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    fr.save(buf, "JPEG", quality=quality)
    return buf.getvalue()
