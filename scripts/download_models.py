#!/usr/bin/env python3
"""Download every on-device model + the benchmark photos into ./models (idempotent).

    python scripts/download_models.py            # required models (~420 MB)
    python scripts/download_models.py --all      # + optional ASR variants

Each archive is extracted into its own directory; nothing downloaded is executed.
"""

from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
HF = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US"
SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
SKIMAGE = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data"

FILES = {
    # Silero VAD v5/v6 (MIT)
    "vad/silero_vad.onnx": "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
    # Piper voices (agent voice: lessac; benchmark "user" voices: ryan, amy)
    "tts/en_US-lessac-medium.onnx": f"{HF}/lessac/medium/en_US-lessac-medium.onnx",
    "tts/en_US-lessac-medium.onnx.json": f"{HF}/lessac/medium/en_US-lessac-medium.onnx.json",
    "tts/en_US-ryan-medium.onnx": f"{HF}/ryan/medium/en_US-ryan-medium.onnx",
    "tts/en_US-ryan-medium.onnx.json": f"{HF}/ryan/medium/en_US-ryan-medium.onnx.json",
    "tts/en_US-amy-medium.onnx": f"{HF}/amy/medium/en_US-amy-medium.onnx",
    "tts/en_US-amy-medium.onnx.json": f"{HF}/amy/medium/en_US-amy-medium.onnx.json",
    # public-domain / CC0 photos from scikit-image's sample data (benchmark only)
    "photos/chelsea.png": f"{SKIMAGE}/chelsea.png",
    "photos/coffee.png": f"{SKIMAGE}/coffee.png",
    "photos/astronaut.png": f"{SKIMAGE}/astronaut.png",
    "photos/rocket.jpg": f"{SKIMAGE}/rocket.jpg",
}
ARCHIVES = {"asr": ["sherpa-onnx-moonshine-base-en-quantized-2026-02-27"]}
OPTIONAL = {"asr": ["sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27",
                    "sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8"]}


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {url.rsplit('/', 1)[-1]} …", end="", flush=True)
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            total += len(chunk)
    tmp.rename(dest)
    print(f" {total / 1e6:.1f} MB")


def safe_extract(tar: tarfile.TarFile, dest: Path) -> None:
    root = dest.resolve()
    for m in tar.getmembers():
        target = (dest / m.name).resolve()
        if not target.is_relative_to(root) or m.issym() or m.islnk():
            raise RuntimeError(f"refusing unsafe archive member {m.name}")
    tar.extractall(dest, filter="data")  # stdlib filter as a second line of defence


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="also fetch optional ASR backends")
    args = ap.parse_args()
    for rel, url in FILES.items():
        p = MODELS / rel
        if p.exists() and p.stat().st_size > 0:
            continue
        fetch(url, p)
    groups = {k: list(v) for k, v in ARCHIVES.items()}
    if args.all:
        for k, v in OPTIONAL.items():
            groups.setdefault(k, []).extend(v)
    for sub, names in groups.items():
        for name in names:
            out = MODELS / sub / name
            if out.exists():
                continue
            arc = MODELS / sub / f"{name}.tar.bz2"
            fetch(f"{SHERPA}/{name}.tar.bz2", arc)
            with tarfile.open(arc) as tar:
                safe_extract(tar, MODELS / sub)
            arc.unlink()
    print(f"models ready in {MODELS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
