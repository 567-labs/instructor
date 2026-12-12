"""Small, SDK-validated OpenAI response builders for offline coverage tests."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from openai.types import Batch, CompletionUsage
from openai.types.chat import ChatCompletion, ChatCompletionChunk, ChatCompletionMessageFunctionToolCall
from openai.types.responses import Response, ResponseFunctionCallArgumentsDeltaEvent, ResponseFunctionToolCall

FinishReason = Literal["stop", "length", "tool_calls", "content_filter", "function_call"]


def tool_call(
    name: str, arguments: Mapping[str, Any] | str, call_id: str = "call_1"
) -> ChatCompletionMessageFunctionToolCall:
    serialized = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return ChatCompletionMessageFunctionToolCall.model_validate(
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": serialized}}
    )


def chat_completion(
    *,
    content: str | None = None,
    tool_calls: Sequence[ChatCompletionMessageFunctionToolCall] | None = None,
    function_call: tuple[str, str] | None = None,
    refusal: str | None = None,
    finish_reason: FinishReason | None = None,
    usage: bool | CompletionUsage = False,
) -> ChatCompletion:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = list(tool_calls)
    if function_call is not None:
        name, arguments = function_call
        message["function_call"] = {"name": name, "arguments": arguments}
    if refusal is not None:
        message["refusal"] = refusal

    reason = finish_reason or ("tool_calls" if tool_calls else "stop")
    completion: dict[str, Any] = {
        "id": "chatcmpl-coverage",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-test",
        "choices": [dict(index=0, finish_reason=reason, message=message)],
    }
    if usage:
        completion["usage"] = (
            {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12} if usage is True else usage
        )
    return ChatCompletion.model_validate(completion)


def chat_chunk(delta: Mapping[str, Any], *, finish_reason: FinishReason | None = None) -> ChatCompletionChunk:
    return ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-stream-coverage",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-test",
            "choices": [{"index": 0, "finish_reason": finish_reason, "delta": dict(delta)}],
        }
    )


def tool_chunks(*parts: str, name: str = "User") -> list[ChatCompletionChunk]:
    chunks = []
    for index, part in enumerate(parts):
        call = dict(index=0, id=f"call-{name.lower()}", type="function", function=dict(name=name, arguments=part))
        chunks.append(chat_chunk({"tool_calls": [call]}, finish_reason="stop" if index == len(parts) - 1 else None))
    return chunks


def value_reply(value: Any, finish_reason: FinishReason = "stop", *, tokens: int | None = None) -> ChatCompletion:
    response = chat_completion(content=json.dumps({"value": value}), finish_reason=finish_reason)
    if tokens is not None:
        response.usage = CompletionUsage(completion_tokens=tokens, prompt_tokens=0, total_tokens=tokens)
    return response


def response_deltas(item_id: str, *deltas: str) -> list[ResponseFunctionCallArgumentsDeltaEvent]:
    return [
        ResponseFunctionCallArgumentsDeltaEvent(
            delta=delta,
            item_id=item_id,
            output_index=0,
            sequence_number=index,
            type="response.function_call_arguments.delta",
        )
        for index, delta in enumerate(deltas, start=1)
    ]


def function_response(model: str, name: str, arguments: str, **options: Any) -> Response:
    call = ResponseFunctionToolCall(type="function_call", call_id="call_local", name=name, arguments=arguments)
    return Response(
        id="resp_local",
        created_at=1,
        model=model,
        object="response",
        output=[call],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
        **options,
    )


def batch(status: str = "completed", *, counts: tuple[int, int, int] | None = None, **fields: Any) -> Batch:
    if counts is not None:
        fields["request_counts"] = dict(zip(("total", "completed", "failed"), counts, strict=True))
    defaults = dict(id="batch_123", object="batch", endpoint="/v1/chat/completions", completion_window="24h")
    files = dict(
        input_file_id="input", output_file_id="out" if status in ("completed", "expired", "cancelled") else None
    )
    return Batch.model_validate(defaults | files | dict(status=status, created_at=1_700_000_000) | fields)
