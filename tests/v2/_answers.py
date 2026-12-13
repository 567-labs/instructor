"""Shared records and SDK replies for provider contracts."""

import json
from typing import Any

import pytest
from pydantic import BaseModel, ValidationInfo, field_validator

from instructor import Provider
from tests.coverage._xai import xai_event


class Answer(BaseModel):
    answer: float

    @field_validator("answer")
    @classmethod
    def scale(cls, value: float, info: ValidationInfo) -> float:
        return value * (info.context or {}).get("scale", 1)


class Address(BaseModel):
    city: str


class Person(BaseModel):
    name: str
    address: Address
    tags: list[str] | None = None
    age: int | None = None


class Value(BaseModel):
    value: int


class User(BaseModel):
    name: str


def sdk_response(provider: Provider, calls: list[tuple[str, Any]], *, text=None, wire=False, limited=False) -> Any:
    """Build a provider reply. HTTP and gRPC loopback services use the wire form."""
    calls = [(name, args if isinstance(args, dict) else {"value": args}) for name, args in calls]
    if provider is Provider.BEDROCK:
        from tests.coverage._bedrock import response

        blocks = [
            {"toolUse": {"name": name, "input": args, "toolUseId": f"t{i}"}} for i, (name, args) in enumerate(calls)
        ]
        raw = response(*blocks) if calls else response({"text": text})
        return dict(raw, stopReason="max_tokens" if limited else "end_turn")
    if provider in (Provider.GENAI, Provider.VERTEXAI):
        gm = pytest.importorskip("google.genai.types")
        parts = [gm.Part.from_function_call(name=name, args=args) for name, args in calls]
        content = gm.Content(role="model", parts=parts if text is None else [gm.Part(text=text)])
        return gm.GenerateContentResponse(
            candidates=[gm.Candidate(content=content, finish_reason="MAX_TOKENS" if limited else "STOP")]
        )
    if provider is Provider.XAI:
        tools = [
            {"id": f"call_{i}", "function": {"name": name, "arguments": json.dumps(args)}}
            for i, (name, args) in enumerate(calls)
        ]
        return xai_event(
            wire=wire, tool_calls=tools, content=text or "", finish="REASON_MAX_LEN" if limited else "REASON_STOP"
        )
    reply = _completion(provider, calls, text, limited)
    if wire:
        return reply.model_dump(mode="json")
    if provider is Provider.MISTRAL:
        from tests.coverage._mistral import models

        return models.ChatCompletionResponse.model_validate(reply.model_dump())
    return reply


def _completion(provider, calls, text, limited):
    if provider is Provider.ANTHROPIC:
        types = pytest.importorskip("anthropic.types")
        from tests.coverage._anthropic import message, tool

        parts = [tool(name, args, f"call_{i}") for i, (name, args) in enumerate(calls)]
        if text is not None:
            parts.append(types.TextBlock(type="text", text=text))
        reason = "tool_use" if calls else "end_turn"
        return message(*parts, stop_reason="max_tokens" if limited else reason)
    from tests.coverage._openai import chat_completion, tool_call

    tools = [tool_call(name, args, f"call_{i}") for i, (name, args) in enumerate(calls)]
    return chat_completion(content=text, tool_calls=tools, usage=True, finish_reason="length" if limited else None)
