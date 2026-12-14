# CPU image for the voice agent (VAD + ASR + TTS run here; the VLM is reached over HTTP).
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
 && apt-get clean
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY web ./web
COPY scripts ./scripts
COPY bench ./bench
RUN uv sync --frozen --no-dev && uv run python scripts/download_models.py
ENV VA_HOST=0.0.0.0 VA_PORT=8080 PATH="/app/.venv/bin:$PATH"
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/api/health')"
CMD ["voiceagent"]
