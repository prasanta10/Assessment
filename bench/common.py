"""Shared helpers for the benchmark scripts."""

from __future__ import annotations

import contextlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))

from voiceagent.metrics import summarize  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def agent_server(url: str | None, env: dict[str, str] | None = None, log_path: Path | None = None):
    """Yield a ws:// URL. Spawns the agent in a *separate process* unless ``url`` is given,
    so benchmark-client work can never steal event-loop time from the server."""
    if url:
        yield url
        return
    port = free_port()
    full_env = {**os.environ, **(env or {}), "VA_PORT": str(port), "VA_HOST": "127.0.0.1"}
    log = open(log_path or RESULTS / "server.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "voiceagent.server", "--log-level", "info"], env=full_env,
                            stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    try:
        deadline = time.time() + 180
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited early; see {log.name}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1) as r:
                    if json.load(r).get("ok"):
                        break
            except OSError:
                time.sleep(0.3)
        else:
            raise RuntimeError("server did not become healthy")
        yield f"ws://127.0.0.1:{port}/ws"
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


def health(ws_url: str) -> dict:
    http = ws_url.replace("ws://", "http://").replace("wss://", "https://").rsplit("/ws", 1)[0]
    with urllib.request.urlopen(f"{http}/api/health", timeout=5) as r:
        return json.load(r)


def machine_info() -> dict:
    cpu = platform.processor() or ""
    with contextlib.suppress(OSError):
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return {"cpu": cpu, "cores": os.cpu_count(), "python": platform.python_version(), "platform": platform.platform()}


def save(name: str, payload: dict) -> Path:
    RESULTS.mkdir(exist_ok=True)
    p = RESULTS / f"{name}.json"
    payload = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": machine_info(), **payload}
    p.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nsaved {p.relative_to(ROOT)}")
    return p


def table(rows: list[list], headers: list[str]) -> str:
    w = [max(len(str(x)) for x in col) for col in zip(headers, *rows, strict=False)]

    def line(r) -> str:
        return "| " + " | ".join(str(x).ljust(n) for x, n in zip(r, w, strict=False)) + " |"

    return "\n".join([line(headers), "|" + "|".join("-" * (n + 2) for n in w) + "|", *map(line, rows)])


__all__ = ["ROOT", "RESULTS", "agent_server", "health", "machine_info", "save", "summarize", "table", "free_port"]
