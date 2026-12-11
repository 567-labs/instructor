"""Construct native xAI events on either side of the choices → outputs rename."""

from typing import Any

import pytest


def xai_event(*, chunk: bool = False, wire: bool = False, finish: str = "REASON_STOP", **part: Any) -> Any:
    chat = pytest.importorskip("xai_sdk.chat")
    proto = chat.chat_pb2.GetChatCompletionChunk if chunk else chat.chat_pb2.GetChatCompletionResponse
    field = proto.DESCRIPTOR.fields_by_number[2].name
    output = {"delta" if chunk else "message": {"role": "ROLE_ASSISTANT", **part}, "finish_reason": finish}
    raw = proto(id="local", model="local-model", **{field: [output]})
    return raw if wire else (chat.Chunk if chunk else chat.Response)(raw, 0)
