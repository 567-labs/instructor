"""Shared records and SDK replies for provider contracts."""

import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel, ValidationInfo, field_validator

from instructor import Mode, Provider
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


PARALLEL_CASES = [(p, Mode.TOOLS) for p in (Provider.OPENAI, Provider.ANTHROPIC, Provider.MISTRAL)] + [
    (p, Mode.PARALLEL_TOOLS) for p in (Provider.OPENAI, Provider.ANTHROPIC, Provider.XAI)
]


def wire_schema(mode, request):
    assert "strict" not in request
    if mode == Mode.TOOLS:
        (tool,) = request["tools"]
        assert tool["type"] == "function"
        spec = tool["function"]
        return spec, spec["parameters"]
    assert request["response_format"]["type"] == "json_schema"
    spec = request["response_format"]["json_schema"]
    return spec, spec["schema"]


def genai_response(*parts, text=None, finish_reason=None):
    types = pytest.importorskip("google.genai.types")
    content = types.Content(role="model", parts=list(parts) if text is None else [types.Part(text=text)])
    return types.GenerateContentResponse(candidates=[types.Candidate(content=content, finish_reason=finish_reason)])


def sdk_response(provider: Provider, calls: list[tuple[str, Any]], *, text=None, wire=False, limited=False) -> Any:
    """Build a provider reply. HTTP and gRPC loopback services use the wire form."""
    tools = [
        (name, args if isinstance(args, dict) else {"value": args}, f"call_{i}") for i, (name, args) in enumerate(calls)
    ]
    done, limit = {
        Provider.ANTHROPIC: ("tool_use" if calls else "end_turn", "max_tokens"),
        Provider.BEDROCK: ("end_turn", "max_tokens"),
        Provider.COHERE: (None, "MAX_TOKENS"),
        Provider.GENAI: ("STOP", "MAX_TOKENS"),
        Provider.VERTEXAI: ("STOP", "MAX_TOKENS"),
        Provider.XAI: ("REASON_STOP", "REASON_MAX_LEN"),
    }.get(provider, (None, "length"))
    reason = limit if limited else done
    match provider:
        case Provider.COHERE:
            return SimpleNamespace(
                text=text, tool_calls=[SimpleNamespace(parameters=d) for _, d, _ in tools], finish_reason=reason
            )
        case Provider.BEDROCK:
            from tests.coverage._bedrock import response

            blocks = [dict(toolUse=dict(name=name, input=args, toolUseId=ref)) for name, args, ref in tools]
            return dict(response(*(blocks or [{"text": text}])), stopReason=reason)
        case Provider.GENAI | Provider.VERTEXAI:
            gm = pytest.importorskip("google.genai.types")
            parts = [gm.Part.from_function_call(name=name, args=args) for name, args, _ in tools]
            return genai_response(*parts, text=text, finish_reason=reason)
        case Provider.XAI:
            assert reason is not None
            items = [dict(id=ref, function=dict(name=name, arguments=json.dumps(args))) for name, args, ref in tools]
            return xai_event(wire=wire, tool_calls=items, content=text, finish=reason)
    return _completion(provider, tools, text, reason, wire)


def _completion(provider, calls, text, reason, wire):
    match provider:
        case Provider.ANTHROPIC:
            types = pytest.importorskip("anthropic.types")
            from tests.coverage._anthropic import message, tool

            parts = [tool(*args) for args in calls]
            if text is not None:
                parts.append(types.TextBlock(type="text", text=text))
            reply = message(*parts, stop_reason=reason)
        case _:
            from tests.coverage._openai import chat_completion, tool_call

            tools = [tool_call(*args) for args in calls]
            reply = chat_completion(content=text, tool_calls=tools, usage=True, finish_reason=reason)
    if wire:
        return reply.model_dump(mode="json")
    if provider is Provider.MISTRAL:
        from tests.coverage._mistral import models

        return models.ChatCompletionResponse.model_validate(reply.model_dump())
    return reply
