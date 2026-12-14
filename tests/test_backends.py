"""VLM backends against fake streaming servers (no network, no keys).

Verifies the wire format each SDK produces (images, system prompt, thinking/effort
settings), token streaming, usage parsing, and that cancelling a turn closes the HTTP
stream (which is what makes a real server abort generation on barge-in).
"""

import asyncio
import json

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from voiceagent.llm.base import ImagePart, LLMRequest, Message, StreamStats


def make_request():
    img = ImagePart(1, b"\xff\xd8fakejpeg", 448, 336)
    return LLMRequest(system="be brief", messages=[Message("user", ["Camera now:", img, "what is this?"])], max_tokens=50)


def fake_openai(state: dict, words: list[str], delay: float = 0.0):
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        state["body"] = body

        async def gen():
            try:
                for i, w in enumerate(words):
                    await asyncio.sleep(delay)
                    chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": body["model"],
                             "choices": [{"index": 0, "delta": {"content": w}, "finish_reason": None}]}
                    yield f"data: {json.dumps(chunk)}\n\n"
                    state["sent"] = i + 1
                done = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": body["model"],
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                yield f"data: {json.dumps(done)}\n\n"
                usage = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": body["model"], "choices": [],
                         "usage": {"prompt_tokens": 321, "completion_tokens": len(words), "total_tokens": 0,
                                   "prompt_tokens_details": {"cached_tokens": 300}}}
                yield f"data: {json.dumps(usage)}\n\n"
                yield "data: [DONE]\n\n"
            except asyncio.CancelledError:
                state["client_disconnected"] = True
                raise

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


async def test_openai_compat_stream_and_usage(serve_app):
    from voiceagent.llm.openai_compat import OpenAICompatBackend

    state = {}
    async with serve_app(fake_openai(state, ["The ", "mug ", "is ", "red."])) as srv:
        be = OpenAICompatBackend(f"http://127.0.0.1:{srv.port}/v1", "test-model", None,
                                 extra_body='{"chat_template_kwargs": {"enable_thinking": false}}')
        stats = StreamStats()
        text = "".join([d async for d in be.stream(make_request(), stats)])
        await be.aclose()
    assert text == "The mug is red."
    body = state["body"]
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"][0] == {"role": "system", "content": "be brief"}
    parts = body["messages"][1]["content"]
    assert parts[1]["type"] == "image_url" and parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert (stats.prompt_tokens, stats.cached_tokens, stats.completion_tokens) == (321, 300, 4)
    assert stats.t_first_token > stats.t_request > 0


async def test_openai_compat_cancel_closes_stream(serve_app):
    from voiceagent.llm.openai_compat import OpenAICompatBackend

    state = {}
    async with serve_app(fake_openai(state, [f"w{i} " for i in range(200)], delay=0.02)) as srv:
        be = OpenAICompatBackend(f"http://127.0.0.1:{srv.port}/v1", "m", None)
        got = []

        async def consume():
            async for d in be.stream(make_request(), StreamStats()):
                got.append(d)

        task = asyncio.create_task(consume())
        await asyncio.sleep(0.25)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0.3)
        sent_after_cancel = state["sent"]
        await asyncio.sleep(0.3)
        await be.aclose()
    assert 0 < len(got) < 200
    assert state["sent"] == sent_after_cancel < 200  # server stopped producing tokens
    assert state.get("client_disconnected")


def fake_anthropic(state: dict, words: list[str], stop_reason: str = "end_turn"):
    app = FastAPI()

    def ev(name, data):
        return f"event: {name}\ndata: {json.dumps(data)}\n\n"

    @app.post("/v1/messages")
    async def messages(req: Request):
        state["body"] = await req.json()
        state["headers"] = dict(req.headers)

        async def gen():
            yield ev("message_start", {"type": "message_start", "message": {
                "id": "msg_1", "type": "message", "role": "assistant", "model": state["body"]["model"], "content": [],
                "stop_reason": None, "stop_sequence": None,
                "usage": {"input_tokens": 12, "output_tokens": 1, "cache_read_input_tokens": 400, "cache_creation_input_tokens": 0}}})
            yield ev("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
            for w in words:
                yield ev("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": w}})
            yield ev("content_block_stop", {"type": "content_block_stop", "index": 0})
            yield ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                                       "usage": {"output_tokens": len(words)}})
            yield ev("message_stop", {"type": "message_stop"})

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


async def test_anthropic_backend_stream(serve_app, monkeypatch):
    state = {}
    async with serve_app(fake_anthropic(state, ["A ", "red ", "mug."])) as srv:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{srv.port}")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        from voiceagent.llm.anthropic_backend import AnthropicBackend

        be = AnthropicBackend(model="claude-opus-5-5", effort="low")
        stats = StreamStats()
        text = "".join([d async for d in be.stream(make_request(), stats)])
        await be.aclose()
    body, headers = state["body"], state["headers"]
    assert text == "A red mug."
    assert body["model"] == "claude-opus-5-5" and body["stream"] is True
    assert body["system"] == "be brief"
    assert body["output_config"] == {"effort": "low"}
    assert "thinking" not in body  # Opus 5.5 always thinks: never send a disabled/budget config
    assert body["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in headers.get("anthropic-beta", "")
    content = body["messages"][0]["content"]
    assert content[1]["type"] == "image" and content[1]["source"]["media_type"] == "image/jpeg"
    assert stats.cached_tokens == 400 and stats.stop_reason == "end_turn"


async def test_anthropic_haiku_disables_thinking_and_refusal_is_spoken(serve_app, monkeypatch):
    state = {}
    async with serve_app(fake_anthropic(state, [], stop_reason="refusal")) as srv:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{srv.port}")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        from voiceagent.llm.anthropic_backend import REFUSAL_REPLY, AnthropicBackend

        be = AnthropicBackend(model="claude-haiku-5-5")
        text = "".join([d async for d in be.stream(make_request(), StreamStats())])
        await be.aclose()
    assert state["body"]["thinking"] == {"type": "disabled"}
    assert "fallbacks" not in state["body"]
    assert text == REFUSAL_REPLY
