"""Provider-neutral VLM request/streaming interface."""

from __future__ import annotations

import base64
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(eq=False)
class ImagePart:
    id: int
    jpeg: bytes
    w: int
    h: int
    _b64: str | None = None

    @property
    def b64(self) -> str:
        if self._b64 is None:
            self._b64 = base64.b64encode(self.jpeg).decode()
        return self._b64


Part = str | ImagePart


@dataclass
class Message:
    role: str  # user | assistant
    parts: list[Part]

    def text(self) -> str:
        return " ".join(p for p in self.parts if isinstance(p, str))


@dataclass
class LLMRequest:
    system: str
    messages: list[Message]
    max_tokens: int = 160
    temperature: float = 0.3


@dataclass
class StreamStats:
    t_request: float = 0.0
    t_first_token: float = 0.0
    t_done: float = 0.0
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    completion_tokens: int | None = None
    stop_reason: str | None = None
    extra: dict = field(default_factory=dict)


class LLMError(RuntimeError):
    """Raised for provider failures; the dialogue layer turns it into a spoken apology."""


class VLMBackend(Protocol):
    name: str
    supports_prewarm: bool

    def stream(self, req: LLMRequest, stats: StreamStats) -> AsyncIterator[str]: ...

    async def prewarm(self, req: LLMRequest) -> None: ...

    async def caption(self, image: ImagePart) -> str: ...

    async def warmup(self) -> None: ...

    async def ping(self) -> None: ...

    async def aclose(self) -> None: ...
