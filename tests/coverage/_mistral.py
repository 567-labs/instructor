"""Real SDK responses for Mistral's two supported model namespaces."""

from importlib import import_module
from typing import Any

import pytest

pytest.importorskip("mistralai")
try:
    models: Any = import_module("mistralai.client.models")
except ModuleNotFoundError as exc:
    if exc.name not in ("mistralai.client", "mistralai.client.models"):
        raise
    models = import_module("mistralai.models")


def tool_call(name, arguments, call_id):
    return models.ToolCall.model_validate(
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
    )


USAGE = {"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13}
MODEL = "mistral-small-latest"


def response(*, content=None, tool_calls=None):
    message = {"role": "assistant", "content": content, "tool_calls": tool_calls}
    return models.ChatCompletionResponse.model_validate(
        {
            "id": "mistral",
            "object": "chat.completion",
            "model": MODEL,
            "created": 1,
            "usage": USAGE,
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        }
    )


def event(*, finish_reason: str | None = None, **delta):
    choices = [{"index": 0, "finish_reason": finish_reason, "delta": delta}] if delta or finish_reason else []
    return models.CompletionEvent.model_validate(
        {"data": {"id": "stream", "model": MODEL, "choices": choices, "usage": None if choices else USAGE}}
    )
