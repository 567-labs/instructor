"""OpenAI Structured Outputs refusals must raise the same error in every mode.

A non-streaming refusal arrives as ``message.refusal`` with ``content=None``. A
streaming one arrives as ``delta.refusal`` pieces after a first chunk with
``refusal: ""``. TOOLS mode already raised for the non-streaming shape; streams
yielded nothing and JSON modes parsed the empty content instead.
"""

from __future__ import annotations

from typing import Any

import pytest
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from pydantic import BaseModel

from instructor import Mode
from instructor.v2.dsl.partial import Partial
from instructor.v2.providers.openai.handlers import (
    OpenAIJSONSchemaHandler,
    OpenAIToolsHandler,
)

REFUSAL = "I'm sorry, I can't help with that."


class User(BaseModel):
    name: str
    age: int


def _chunk(
    delta: dict[str, Any], finish_reason: str | None = None
) -> ChatCompletionChunk:
    return ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-refusal",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-test",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
    )


def _refusal_stream() -> list[ChatCompletionChunk]:
    return [
        _chunk({"role": "assistant", "content": None, "refusal": ""}),
        _chunk({"refusal": "I'm sorry, "}),
        _chunk({"refusal": "I can't help with that."}),
        _chunk({}, finish_reason="stop"),
    ]


HANDLERS = [OpenAIToolsHandler, OpenAIJSONSchemaHandler]


@pytest.mark.asyncio
@pytest.mark.parametrize("handler_cls", HANDLERS)
async def test_streamed_refusal_raises(handler_cls: type) -> None:
    handler = handler_cls()
    model = Partial[User]

    with pytest.raises(AssertionError, match=REFUSAL):
        list(handler.parse_response(iter(_refusal_stream()), model, stream=True))

    async def events():
        for chunk in _refusal_stream():
            yield chunk

    with pytest.raises(AssertionError, match=REFUSAL):
        _ = [
            item async for item in handler.parse_response(events(), model, stream=True)
        ]


def test_json_schema_refusal_raises_like_tools() -> None:
    response = ChatCompletion.model_validate(
        {
            "id": "chatcmpl-refusal",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-test",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "refusal": REFUSAL,
                    },
                    "finish_reason": "stop",
                }
            ],
        }
    )
    assert OpenAIJSONSchemaHandler.mode is Mode.JSON_SCHEMA

    for handler in (OpenAIToolsHandler(), OpenAIJSONSchemaHandler()):
        with pytest.raises(AssertionError, match=REFUSAL):
            handler.parse_response(response, User)
