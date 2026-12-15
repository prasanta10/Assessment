"""OpenAI-compatible streaming backend.

Works with any server that speaks ``/v1/chat/completions`` with image inputs:
self-hosted **vLLM** / SGLang / LMDeploy / Ollama / llama.cpp, or hosted APIs with an
OpenAI-compatible endpoint (Google Gemini, Groq, OpenAI, OpenRouter, Together, ...).
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

import openai

from .base import ImagePart, LLMError, LLMRequest, Message, StreamStats

log = logging.getLogger(__name__)

CAPTION_PROMPT = "Describe this camera frame in at most 12 words. Name the main objects and any readable text."


def _now() -> float:
    from ..events import now

    return now()


class OpenAICompatBackend:
    name = "openai"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None,
        timeout_s: float = 20.0,
        prewarm: bool = True,
        extra_body: str = "",
    ):
        self.model = model
        self.client = openai.AsyncOpenAI(
            base_url=base_url,
            api_key=api_key or "EMPTY",  # vLLM without --api-key accepts any token
            timeout=timeout_s,
            max_retries=0,  # never retry silently inside a real-time turn
        )
        self.supports_prewarm = prewarm
        self.extra_body = json.loads(extra_body) if extra_body else {}
        self._usage_ok = True

    # ---- request building -------------------------------------------------------
    @staticmethod
    def _content(m: Message):
        if all(isinstance(p, str) for p in m.parts):
            return "\n".join(m.parts)
        out = []
        for p in m.parts:
            if isinstance(p, ImagePart):
                out.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{p.b64}"}})
            else:
                out.append({"type": "text", "text": p})
        return out

    def _messages(self, req: LLMRequest) -> list[dict]:
        msgs = [{"role": "system", "content": req.system}] if req.system else []
        msgs += [{"role": m.role, "content": self._content(m)} for m in req.messages]
        return msgs

    # ---- API --------------------------------------------------------------------
    async def stream(self, req: LLMRequest, stats: StreamStats) -> AsyncIterator[str]:
        kwargs = dict(
            model=self.model,
            messages=self._messages(req),
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            stream=True,
        )
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        if self._usage_ok:
            kwargs["stream_options"] = {"include_usage": True}
        stats.t_request = _now()
        try:
            try:
                stream = await self.client.chat.completions.create(**kwargs)
            except openai.BadRequestError as e:
                if not self._usage_ok or "stream_options" not in str(e):
                    raise
                self._usage_ok = False  # provider rejects usage reporting: retry once without it
                kwargs.pop("stream_options")
                stream = await self.client.chat.completions.create(**kwargs)
            async with stream:  # closing the stream aborts generation server-side
                async for chunk in stream:
                    if chunk.usage is not None:
                        u = chunk.usage
                        stats.prompt_tokens = u.prompt_tokens
                        stats.completion_tokens = u.completion_tokens
                        details = getattr(u, "prompt_tokens_details", None)
                        stats.cached_tokens = getattr(details, "cached_tokens", None) if details else None
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    if choice.finish_reason:
                        stats.stop_reason = choice.finish_reason
                    delta = choice.delta.content if choice.delta else None
                    if delta:
                        if not stats.t_first_token:
                            stats.t_first_token = _now()
                        yield delta
        except openai.APIConnectionError as e:
            raise LLMError(f"cannot reach VLM server: {e}") from e
        except openai.RateLimitError as e:
            raise LLMError("VLM rate limited") from e
        except openai.APIStatusError as e:
            raise LLMError(f"VLM error {e.status_code}: {e.message}") from e
        finally:
            stats.t_done = _now()

    async def prewarm(self, req: LLMRequest) -> None:
        """Prefill system + history + current image so the KV prefix is cached server-side."""
        if not self.supports_prewarm:
            return
        try:
            await self.client.chat.completions.create(
                model=self.model, messages=self._messages(req), max_tokens=1, temperature=0.0,
                **({"extra_body": self.extra_body} if self.extra_body else {}),
            )
        except openai.OpenAIError as e:
            log.debug("prewarm failed: %s", e)

    async def caption(self, image: ImagePart) -> str:
        req = LLMRequest(system="", messages=[Message("user", [image, CAPTION_PROMPT])], max_tokens=32, temperature=0.0)
        out = []
        async for d in self.stream(req, StreamStats()):
            out.append(d)
        return "".join(out).strip().rstrip(".")

    async def warmup(self) -> None:
        req = LLMRequest(system="Reply with one word.", messages=[Message("user", ["Say ready."])], max_tokens=2)
        async for _ in self.stream(req, StreamStats()):
            pass

    async def ping(self) -> None:
        await self.client.models.list()

    async def aclose(self) -> None:
        await self.client.close()
