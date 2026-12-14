"""Phase 2 benchmark: visual frame filtering, compute saved vs information retained.

A synthetic 8 fps camera session (~2 minutes, ~24 scene segments) with ground truth:
scenes are shown for 1.5-7 s, joined by cuts, pans (displacement + motion blur) or a
hand occluding the lens; inside a scene there is sensor noise, jitter, occasional
shake bursts and auto-exposure drift (none of which should create a keyframe); some
scenes are revisited later.

Policies compared:
  ours        FrameFilter (change + settle + sharpest-of-run, shift/illumination/colour aware)
  naive-diff  forward a frame whenever plain luma difference vs last forwarded > threshold
  uniform-1   forward 1 frame per second
  all-frames  forward every frame (what "stream the video into the VLM" costs)

    uv run python bench/bench_vision.py
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np
from common import ROOT, save, summarize, table
from PIL import Image, ImageDraw

from voiceagent.sim.assets import camera_frame, render_scene
from voiceagent.vision.frame_filter import FrameFilter, analyze, zmad
from voiceagent.vision.pipeline import prepare_image

FPS = 8
TOKENS_PER_IMAGE = (448 // 32) * (336 // 32)  # Qwen3-VL family at 448x336


@dataclass
class Frame:
    t: float
    jpeg: bytes
    seg: int  # ground-truth segment index, -1 = transition (pan/occlusion)
    scene: str


def scene_pool():
    named = ["red_circle_blue_square", "text_open", "three_stars", "green_triangle", "number_42", "arrow_left",
             "word_banana", "orange_square", "blue_circle", "purple_heart"]
    pool = {n: render_scene(n) for n in named}
    pool.update({f"scene{i}": render_scene(f"scene{i}") for i in range(1, 11)})
    photos = ROOT / "models" / "photos"
    if photos.exists():
        for p in sorted(photos.glob("*.png")) + sorted(photos.glob("*.jpg")):
            pool[p.stem] = Image.open(p).convert("RGB").resize((640, 480))
    return pool


def occluded(img: Image.Image, frac: float) -> Image.Image:
    im = img.copy()
    d = ImageDraw.Draw(im)
    x = int(-200 + frac * 900)
    d.ellipse([x - 260, 40, x + 260, 560], fill=(196, 140, 110))  # a hand passing in front of the lens
    return im


def make_session(seed: int = 0, n_segments: int = 24):
    rng = np.random.default_rng(seed)
    pool = scene_pool()
    names = list(pool)
    order = list(rng.choice(names, size=n_segments - 4, replace=False)) if len(names) >= n_segments - 4 else list(rng.choice(names, n_segments - 4))
    for _ in range(4):  # revisit a few earlier scenes
        order.insert(int(rng.integers(3, len(order))), order[int(rng.integers(0, 3))])
    frames: list[Frame] = []
    segs = []
    t = 0.0
    for si, name in enumerate(order):
        img = pool[name]
        dwell = float(rng.uniform(1.5, 7.0))
        drift = rng.random() < 0.3
        shake_at = float(rng.uniform(0, dwell)) if rng.random() < 0.3 else None
        n = int(dwell * FPS)
        segs.append({"name": name, "start": t, "end": t + n / FPS})
        for k in range(n):
            tt = t + k / FPS
            br = 0.85 + 0.3 * k / max(1, n) if drift else 1.0
            shaking = shake_at is not None and abs(k / FPS - shake_at) < 0.5
            jit, blur = (5.0, 2.5) if shaking else (1.5, 0.0)  # hand shake: displacement + motion blur
            frames.append(Frame(tt, camera_frame(img, tt, seed=seed, jitter_px=jit, brightness=br, blur=blur), si, name))
        t += n / FPS
        if si == len(order) - 1:
            break
        nxt = pool[order[si + 1]]
        kind = rng.choice(["cut", "pan", "occlusion"], p=[0.3, 0.45, 0.25])
        if kind == "pan":
            m = int(rng.integers(4, 9))
            sign = 1 if rng.random() < 0.5 else -1
            for k in range(m):
                frac = (k + 1) / (m + 1)
                src, off = (img, -sign * 640 * frac * 2) if frac < 0.5 else (nxt, sign * 640 * (1 - frac) * 2)
                frames.append(Frame(t, camera_frame(src, t, seed=seed, blur=6, shift=(off, 0)), -1, "transition"))
                t += 1 / FPS
        elif kind == "occlusion":
            m = int(rng.integers(3, 6))
            for k in range(m):
                frac = (k + 1) / (m + 1)
                frames.append(Frame(t, camera_frame(occluded(img if frac < 0.5 else nxt, frac), t, seed=seed, blur=3), -1, "transition"))
                t += 1 / FPS
    return frames, segs


def run_policies(frames: list[Frame], ff_kwargs: dict | None = None):
    analyses, t_an = [], []
    for f in frames:
        c0 = time.perf_counter()
        analyses.append(analyze(f.jpeg, f.t))
        t_an.append((time.perf_counter() - c0) * 1000)
    out = {}
    # ours
    ff = FrameFilter(**(ff_kwargs or {}))
    picks, t_dec = [], []
    for i, a in enumerate(analyses):
        c0 = time.perf_counter()
        kf = ff.step(a)
        t_dec.append((time.perf_counter() - c0) * 1000)
        if kf is not None:
            picks.append(analyses.index(kf))
    out["ours"] = picks
    # naive diff
    picks, last = [], None
    for i, a in enumerate(analyses):
        if last is None or zmad(a.z, last.z) >= 0.4:
            picks.append(i)
            last = a
    out["naive-diff"] = picks
    out["uniform-1"] = list(range(0, len(frames), FPS))
    out["all-frames"] = list(range(len(frames)))
    return out, analyses, {"analyze_ms": summarize(t_an), "decide_ms": summarize(t_dec)}


def score(picks, frames, segs, analyses):
    clean = [i for i in picks if frames[i].seg >= 0]
    # a segment showing the same scene as the one right before it is not a visual change
    eligible = [s for s in range(len(segs)) if segs[s]["end"] - segs[s]["start"] >= 1.0
                and not (s > 0 and segs[s]["name"] == segs[s - 1]["name"])]
    captured, lat, sharp_ratio = set(), [], []
    for s in eligible:
        idx = [i for i in clean if frames[i].seg == s]
        if idx:
            captured.add(s)
            lat.append((frames[idx[0]].t - segs[s]["start"]) * 1000)
            seg_sharp = [analyses[j].sharpness for j, f in enumerate(frames) if f.seg == s]
            sharp_ratio.append(np.mean([analyses[i].sharpness for i in idx]) / max(seg_sharp))
    dur_min = (frames[-1].t - frames[0].t) / 60
    return {
        "forwarded": len(picks),
        "forwarded_ratio": round(len(picks) / len(frames), 4),
        "tokens_per_min": round(len(picks) * TOKENS_PER_IMAGE / dur_min),
        "segment_recall": round(len(captured) / len(eligible), 4),
        "clean_pick_rate": round(len(clean) / max(1, len(picks)), 4),
        "picks_per_captured_segment": round(len(clean) / max(1, len(captured)), 2),
        "sharpness_vs_best": round(float(np.mean(sharp_ratio)), 3) if sharp_ratio else None,
        "capture_latency_ms": summarize(lat),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    all_res = {}
    agg: dict[str, list[dict]] = {}
    timing = None
    n_frames = 0
    for seed in map(int, args.seeds.split(",")):
        print(f"rendering session seed={seed}…")
        frames, segs = make_session(seed)
        n_frames += len(frames)
        picks, analyses, timing = run_policies(frames)
        res = {name: score(p, frames, segs, analyses) for name, p in picks.items()}
        all_res[seed] = {"frames": len(frames), "segments": len(segs), "duration_s": frames[-1].t, "policies": res}
        for k, v in res.items():
            agg.setdefault(k, []).append(v)
    # cost of the expensive path (full decode -> resize -> encode) per forwarded frame
    sample = frames[len(frames) // 2].jpeg
    c0 = time.perf_counter()
    for _ in range(30):
        prepare_image(sample, 448, 82)
    prep_ms = (time.perf_counter() - c0) / 30 * 1000

    rows = []
    summary = {}
    for name, rs in agg.items():
        m = {k: float(np.mean([r[k] for r in rs])) for k in ("forwarded_ratio", "tokens_per_min", "segment_recall",
                                                             "clean_pick_rate", "picks_per_captured_segment")}
        sv = [r["sharpness_vs_best"] for r in rs if r["sharpness_vs_best"] is not None]
        m["sharpness_vs_best"] = float(np.mean(sv)) if sv else None
        lat = [r["capture_latency_ms"]["p50"] for r in rs if r["capture_latency_ms"]]
        m["capture_latency_p50_ms"] = float(np.mean(lat)) if lat else None
        summary[name] = m
        rows.append([name, f"{100 * m['forwarded_ratio']:.1f}%", int(m["tokens_per_min"]), f"{100 * m['segment_recall']:.1f}%",
                     f"{100 * m['clean_pick_rate']:.1f}%", f"{m['picks_per_captured_segment']:.2f}",
                     f"{m['sharpness_vs_best']:.2f}" if m["sharpness_vs_best"] else "-",
                     f"{m['capture_latency_p50_ms']:.0f}" if m["capture_latency_p50_ms"] is not None else "-"])
    print(table(rows, ["policy", "frames forwarded", "img tokens/min", "scene recall", "clean picks", "picks/scene",
                       "sharpness vs best", "capture p50 ms"]))
    print(f"\nper-frame analysis {timing['analyze_ms']['p50']} ms (p50) + decision {timing['decide_ms']['p50']} ms; "
          f"full decode+resize+encode {prep_ms:.2f} ms per forwarded frame")
    save("vision", {"fps": FPS, "tokens_per_image": TOKENS_PER_IMAGE, "frames_total": n_frames, "summary": summary,
                    "timing": {**timing, "prepare_ms": round(prep_ms, 3)}, "sessions": all_res})


if __name__ == "__main__":
    main()
