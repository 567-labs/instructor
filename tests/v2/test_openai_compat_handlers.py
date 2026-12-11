"""Shared chat and strict-schema contracts across OpenAI-compatible providers."""

from copy import deepcopy

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel

from instructor import Mode, Provider
from instructor.v2.core.errors import ResponseParsingError
from instructor.v2.core.registry import mode_registry
from instructor.v2.providers.openrouter.handlers import (
    OpenRouterJSONSchemaHandler,
    handle_openrouter_structured_outputs,
)
from tests.coverage._openai import chat_completion, tool_call
from tests.v2._answers import Answer

PROVIDERS = (Provider.OPENAI, Provider.MISTRAL, Provider.WRITER)


def test_openrouter_schema_retries_ask_for_json():
    assert mode_registry.get_handler_class(Provider.OPENROUTER, Mode.JSON_SCHEMA) is OpenRouterJSONSchemaHandler
    handlers = mode_registry.get_handlers(Provider.OPENROUTER, Mode.JSON_SCHEMA)
    request = handlers.reask_handler({"messages": []}, chat_completion(content="{}"), ValueError("Missing amount"))
    feedback = request["messages"][-1]["content"]
    assert "JSON" in feedback and "Missing amount" in feedback


class Address(BaseModel):
    street: str
    city: str | None = None


class User(BaseModel):
    name: str
    address: Address
    tags: list[str] | None = None


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.MD_JSON])
def test_nested_request_and_validated_reply(provider, mode):
    handler = mode_registry.get_handlers(provider, mode)
    turns = [{"role": "system", "content": "Be helpful."}, {"role": "user", "content": "Test"}]
    options = {"messages": turns, "max_tokens": 500, "temperature": 0.7}
    original = deepcopy(options)
    model, request = handler.request_handler(User, options)
    assert options == original
    assert request["max_tokens"] == 500 and request["temperature"] == 0.7
    answer = User(name="Ada", address=Address(street="Main"))
    if mode is Mode.TOOLS:
        (tool,) = request["tools"]
        assert tool["type"] == "function"
        params = tool["function"]["parameters"]
        assert sorted(params["required"]) == ["address", "name"]
        assert params["properties"].keys() == {"name", "address", "tags"}
        reply = chat_completion(tool_calls=[tool_call("User", answer.model_dump())])
    else:
        system = request["messages"][0]
        assert system["role"] == "system"
        assert "Be helpful." in system["content"] and "json_schema" in system["content"]
        reply = chat_completion(content=f"```json\n{answer.model_dump_json()}\n```")
    assert model is not None
    result = handler.response_parser(reply, model, strict=True)
    assert isinstance(result, User) and result.model_dump() == answer.model_dump()


@pytest.mark.parametrize("provider", PROVIDERS)
@given(st.text(max_size=25))
def test_tools_requests_own_their_function_schema(provider, suffix):
    handler = mode_registry.get_handlers(provider, Mode.TOOLS)
    prepared, first = handler.request_handler(Answer, {"messages": []})
    if provider is Provider.WRITER:
        assert first["tool_choice"] == "auto"
    if provider is Provider.MISTRAL:
        assert first["tool_choice"] == "any"
    first["tools"][0]["function"]["parameters"]["required"].append(suffix)
    same, second = handler.request_handler(Answer, {"messages": []})
    assert same is prepared
    assert second["tools"][0]["function"]["parameters"]["required"] == ["answer"]


@given(paths=st.lists(st.sampled_from(["tools", "schema", "router", "plain", "relaxed"]), min_size=1, max_size=12))
def test_strict_schemas_are_recursive_and_isolated_across_calls(paths):
    for path in paths:
        if path in ("tools", "plain"):
            prepare = mode_registry.get_handlers(Provider.OPENAI, Mode.TOOLS).request_handler
            _, request = prepare(User, {"strict": True} if path == "tools" else {})
            assert "strict" not in request
            spec = request["tools"][0]["function"]
            schema = spec["parameters"]
        else:
            prepare = (
                handle_openrouter_structured_outputs
                if path == "router"
                else mode_registry.get_handlers(Provider.OPENAI, Mode.JSON_SCHEMA).request_handler
            )
            _, request = prepare(User, {"strict": False} if path == "relaxed" else {})
            assert request["response_format"]["type"] == "json_schema"
            spec = request["response_format"]["json_schema"]
            schema = spec["schema"]
        assert spec["name"] == "User"
        strict = path not in ("plain", "relaxed")
        assert spec.get("strict") is (True if strict else None)
        for node, optional in ((schema, "tags"), (schema["$defs"]["Address"], "city")):
            assert node["type"] == "object"
            assert node.get("additionalProperties") is (False if strict else None)
            keys = set(node["properties"])
            assert set(node["required"]) == (keys if strict else keys - {optional})
            assert ("default" in node["properties"][optional]) != strict
            node["properties"].clear()  # A caller must never poison the next request.


@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.JSON_SCHEMA, Mode.MD_JSON])
def test_mistral_reask_with_and_without_tool_calls(mode):
    handler = mode_registry.get_handlers(Provider.MISTRAL, mode)
    turns = [{"role": "user", "content": "extract"}]
    for tools in [True, False] if mode is Mode.TOOLS else [False]:
        text = '{"answer":"bad"}'
        raw = chat_completion(content=text, tool_calls=[tool_call("Answer", text)] if tools else [])
        if mode is Mode.TOOLS and not tools:
            with pytest.raises(ResponseParsingError, match="No tool calls found"):
                handler.response_parser(raw, Answer)
        result = handler.reask_handler({"messages": turns}, raw, ValueError("bad score"))["messages"]
        assert len(turns) == 1
        assert [row["role"] for row in result] == ["user", "assistant", "tool" if tools else "user"]
        assert "Validation Error" in result[-1]["content"] and "bad score" in result[-1]["content"]
