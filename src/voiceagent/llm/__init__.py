from __future__ import annotations

from ..config import Settings
from .base import ImagePart, LLMError, LLMRequest, Message, StreamStats, VLMBackend


def make_backend(cfg: Settings) -> VLMBackend:
    if cfg.llm_backend == "mock":
        from .mock import MockBackend

        return MockBackend()
    if cfg.llm_backend == "anthropic":
        from .anthropic_backend import AnthropicBackend

        return AnthropicBackend(cfg.anthropic_model, cfg.anthropic_effort, cfg.anthropic_max_tokens, cfg.llm_timeout_s)
    if cfg.llm_backend == "openai":
        from .openai_compat import OpenAICompatBackend

        return OpenAICompatBackend(
            cfg.llm_base_url, cfg.llm_model, cfg.llm_api_key(), cfg.llm_timeout_s, cfg.llm_prewarm, cfg.llm_extra_body
        )
    raise ValueError(f"unknown llm_backend {cfg.llm_backend!r} (openai | anthropic | mock)")


__all__ = ["ImagePart", "LLMError", "LLMRequest", "Message", "StreamStats", "VLMBackend", "make_backend"]
