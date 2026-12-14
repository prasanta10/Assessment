import asyncio
import socket
from pathlib import Path

import pytest
import uvicorn

from voiceagent.config import ROOT, Settings

MODELS = ROOT / "models"
HAVE_MODELS = all(
    (MODELS / p).exists()
    for p in ["vad/silero_vad.onnx", "tts/en_US-lessac-medium.onnx", "tts/en_US-ryan-medium.onnx",
              "asr/sherpa-onnx-moonshine-base-en-quantized-2026-02-27"]
)
needs_models = pytest.mark.skipif(not HAVE_MODELS, reason="speech models not downloaded (run `make models`)")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServerHandle:
    def __init__(self, app, port):
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        self.port = port
        self.task = None

    @property
    def url(self):
        return f"ws://127.0.0.1:{self.port}/ws"

    async def __aenter__(self):
        self.task = asyncio.create_task(self.server.serve())
        while not self.server.started:
            await asyncio.sleep(0.02)
        return self

    async def __aexit__(self, *exc):
        self.server.should_exit = True
        await self.task


@pytest.fixture
def agent_server(tmp_path):
    """Factory: start the real agent app (mock VLM by default) on a free port."""
    from voiceagent.server import create_app

    def make(**overrides):
        port = free_port()
        cfg = Settings(**{"llm_backend": "mock", "runs_dir": str(tmp_path / "runs"), "port": port,
                          "vision_captions": False, **overrides})
        return ServerHandle(create_app(cfg), port)

    return make


@pytest.fixture
def serve_app():
    def make(app):
        return ServerHandle(app, free_port())

    return make


def pytest_configure(config):
    Path(ROOT / "runs").mkdir(exist_ok=True)
