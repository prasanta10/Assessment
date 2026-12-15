"""FastAPI app: serves the browser client and the streaming WebSocket endpoint.

Run:  ``uv run voiceagent`` (or ``python -m voiceagent.server --help``)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import ROOT, Settings
from .session import Resources, run_session

log = logging.getLogger("voiceagent")
WEB = ROOT / "web"
NO_CACHE = {"Cache-Control": "no-cache"}  # always revalidate the client files (a cheap ETag check)


class ClientFiles(StaticFiles):
    """Static web client that browsers never serve from a stale cache after an update."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers.update(NO_CACHE)
        return response


def create_app(cfg: Settings | None = None) -> FastAPI:
    cfg = cfg or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        res = Resources(cfg)
        await res.warmup()
        app.state.res = res
        yield
        await res.aclose()

    app = FastAPI(title="Realtime Multimodal Voice Agent", lifespan=lifespan)
    if WEB.exists():
        app.mount("/static", ClientFiles(directory=WEB), name="static")

    @app.get("/")
    async def index():
        return FileResponse(WEB / "index.html", headers=NO_CACHE)

    @app.get("/api/health")
    async def health():
        res: Resources = app.state.res
        return {"ok": True, "llm": res.llm.name, "model": getattr(res.llm, "model", None), "asr": res.asr.name,
                "tts": res.tts.name, "sample_rate": res.tts.sample_rate, "sessions": len(res.live)}

    @app.get("/api/metrics")
    async def metrics():
        res: Resources = app.state.res
        return JSONResponse({"summary": res.store.summary(), "live": [v["stats"]() for v in res.live.values()]})

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        try:
            first = await asyncio.wait_for(ws.receive_text(), timeout=10)
            hello = json.loads(first)
            if hello.get("type") != "hello":
                await ws.close(code=1002, reason="expected hello")
                return
            await run_session(ws, app.state.res, hello)
        except (TimeoutError, WebSocketDisconnect, json.JSONDecodeError):
            pass
        except RuntimeError as e:  # send after close during shutdown
            log.debug("websocket closed: %s", e)

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Real-time multimodal voice agent server")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("--llm", dest="llm_backend", help="openai | anthropic | mock")
    ap.add_argument("--base-url", dest="llm_base_url", help="OpenAI-compatible base URL, e.g. http://gpu-box:8000/v1")
    ap.add_argument("--model", dest="llm_model")
    ap.add_argument("--asr", dest="asr_backend", help="moonshine-base | moonshine-tiny | nemo-streaming")
    ap.add_argument("--tts", dest="tts_backend", help="piper | mock")
    ap.add_argument("--log-level", default="info")
    args = ap.parse_args()
    overrides = {k: v for k, v in vars(args).items() if v is not None and k != "log_level"}
    cfg = Settings.from_env(**overrides)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import uvicorn

    uvicorn.run(
        create_app(cfg),
        host=cfg.host,
        port=cfg.port,
        log_level=args.log_level,
        ws_ping_interval=10,
        ws_ping_timeout=20,
        ws_max_size=8 * 1024 * 1024,
    )


if __name__ == "__main__":
    main()
