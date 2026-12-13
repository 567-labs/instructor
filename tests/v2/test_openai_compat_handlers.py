"""Shared chat and strict-schema contracts across OpenAI-compatible providers."""

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel

from instructor import Mode, Provider
from instructor.v2.core.registry import mode_registry
from instructor.v2.providers.openrouter.handlers import (
    OpenRouterJSONSchemaHandler,
    handle_openrouter_structured_outputs,
)
from tests.coverage._openai import chat_completion
from tests.v2._answers import Answer, wire_schema

CHOICES = {
    Provider.OPENAI: {"type": "function", "function": {"name": "Answer"}},
    Provider.MISTRAL: "any",
    Provider.WRITER: "auto",
}


def test_openrouter_schema_retries_ask_for_json():
    assert mode_registry.get_handler_class(Provider.OPENROUTER, Mode.JSON_SCHEMA) is OpenRouterJSONSchemaHandler
    handlers = mode_registry.get_handlers(Provider.OPENROUTER, Mode.JSON_SCHEMA)
    request = handlers.reask_handler({"messages": []}, chat_completion(content="{}"), ValueError("Missing amount"))
    feedback = request["messages"][-1]["content"]
    assert "JSON" in feedback
    assert "Missing amount" in feedback


class Address(BaseModel):
    street: str
    city: str | None = None


class User(BaseModel):
    name: str
    address: Address
    tags: list[str] | None = None


@pytest.mark.parametrize("provider", CHOICES)
@given(st.text(max_size=25))
def test_tools_requests_own_their_function_schema(provider, suffix):
    handler = mode_registry.get_handlers(provider, Mode.TOOLS)
    prepared, first = handler.request_handler(Answer, {"messages": []})
    assert first["tool_choice"] == CHOICES[provider]
    first["tools"][0]["function"]["parameters"]["required"].append(suffix)
    same, second = handler.request_handler(Answer, {"messages": []})
    assert same is prepared
    assert second["tools"][0]["function"]["parameters"]["required"] == ["answer"]


def _request_schema(path):
    mode, options = {
        "tools": (Mode.TOOLS, {"strict": True}),
        "plain": (Mode.TOOLS, {}),
        "relaxed": (Mode.JSON_SCHEMA, {"strict": False}),
    }.get(path, (Mode.JSON_SCHEMA, {}))
    prepare = mode_registry.get_handlers(Provider.OPENAI, mode).request_handler
    if path == "router":
        prepare = handle_openrouter_structured_outputs
    _, request = prepare(User, options)
    return wire_schema(mode, request)


@given(paths=st.lists(st.sampled_from(["tools", "schema", "router", "plain", "relaxed"]), min_size=1, max_size=12))
def test_strict_schemas_are_recursive_and_isolated_across_calls(paths):
    for path in paths:
        spec, schema = _request_schema(path)
        assert spec["name"] == "User"
        relaxed = path in ("plain", "relaxed")
        assert ("strict" in spec) != relaxed
        assert spec.get("strict", True) is True
        for node, optional in ((schema, "tags"), (schema["$defs"]["Address"], "city")):
            assert node["type"] == "object"
            assert ("additionalProperties" in node) != relaxed
            assert node.get("additionalProperties", False) is False
            assert set(node["required"]) | {optional} == node["properties"].keys()
            assert (optional not in node["required"]) == relaxed
            assert ("default" in node["properties"][optional]) == relaxed
            node["properties"].clear()  # A caller must never poison the next request.
