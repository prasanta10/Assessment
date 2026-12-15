"""Claude backend (official Anthropic SDK), for users who bring an ANTHROPIC_API_KEY.

Latency notes for a voice agent:
* ``claude-opus-5-5`` (default) always thinks; we request ``effort: low`` to keep the
  time-to-first-token as small as the model allows. Expect TTFAB above the 500 ms
  target with Opus; set ``VA_ANTHROPIC_MODEL=claude-haiku-5-5`` if latency matters
  more than depth, in which case thinking is disabled outright.
* For Opus/Sonnet 5.5 and Fable models the server-side refusal fallback is enabled
  (``fallbacks: "default"``), so a policy decline is retried on a fallback model
  inside the same call instead of ending the turn with no audio.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator

import anthropic

from .base import ImagePart, LLMError, LLMRequest, Message, StreamStats
from .openai_compat import CAPTION_PROMPT

log = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACK_MODELS = ("claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1")
REFUSAL_REPLY = "Sorry, I can't help with that one."


def _now() -> float:
    from ..events import now

    return now()


class AnthropicBackend:
    name = "anthropic"
    supports_prewarm = False  # prompt caching is used instead (cache_control below)

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", max_tokens: int = 4096, timeout_s: float = 30.0):
        # Credentials resolve from ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN / `ant auth login`.
        self.client = anthropic.AsyncAnthropic(timeout=timeout_s, max_retries=0)
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens

    @staticmethod
    def _content(m: Message):
        out = []
        for p in m.parts:
            if isinstance(p, ImagePart):
                out.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": p.b64}})
            elif p:
                out.append({"type": "text", "text": p})
        return out or [{"type": "text", "text": "..."}]

    def _params(self, req: LLMRequest) -> dict:
        params = dict(
            model=self.model,
            # Thinking tokens share max_tokens on always-thinking models: the reply
            # length is controlled by the system prompt, not by a small cap.
            max_tokens=self.max_tokens,
            system=req.system or anthropic.NOT_GIVEN,
            messages=[{"role": m.role, "content": self._content(m)} for m in req.messages],
            cache_control={"type": "ephemeral"},
            output_config={"effort": self.effort},
        )
        if self.model.startswith("claude-haiku-5"):
            params["thinking"] = {"type": "disabled"}  # accepted at effort <= high on Haiku 5.5
        return params

    def _stream_ctx(self, params: dict):
        if self.model in FALLBACK_MODELS:
            return self.client.beta.messages.stream(**params, betas=[FALLBACK_BETA], fallbacks="default")
        return self.client.messages.stream(**params)

    async def stream(self, req: LLMRequest, stats: StreamStats) -> AsyncIterator[str]:
        stats.t_request = _now()
        try:
            async with self._stream_ctx(self._params(req)) as stream:
                async for text in stream.text_stream:
                    if text:
                        if not stats.t_first_token:
                            stats.t_first_token = _now()
                        yield text
                final = await stream.get_final_message()
            stats.stop_reason = final.stop_reason
            u = final.usage
            stats.prompt_tokens = (u.input_tokens or 0) + (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0)
            stats.cached_tokens = u.cache_read_input_tokens
            stats.completion_tokens = u.output_tokens
            if final.stop_reason == "refusal":
                details = getattr(final, "stop_details", None)
                log.warning("Claude declined (category=%s)", getattr(details, "category", None))
                if not stats.t_first_token:
                    stats.t_first_token = _now()
                    yield REFUSAL_REPLY
        except anthropic.AuthenticationError as e:
            raise LLMError("Anthropic credentials missing or invalid (set ANTHROPIC_API_KEY)") from e
        except anthropic.NotFoundError as e:
            raise LLMError(f"unknown Claude model {self.model!r}") from e
        except anthropic.RateLimitError as e:
            raise LLMError("Claude rate limited") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Claude API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError(f"cannot reach the Claude API: {e}") from e
        finally:
            stats.t_done = _now()

    async def prewarm(self, req: LLMRequest) -> None:
        return None

    async def caption(self, image: ImagePart) -> str:
        req = LLMRequest(system="", messages=[Message("user", [image, CAPTION_PROMPT])])
        out = [d async for d in self.stream(req, StreamStats())]
        return "".join(out).strip().rstrip(".")

    async def warmup(self) -> None:
        await self.ping()

    async def ping(self) -> None:
        await self.client.models.retrieve(self.model)

    async def aclose(self) -> None:
        await self.client.close()
