"""Shared chat and strict-schema contracts across OpenAI-compatible providers."""

from copy import deepcopy

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel

from instructor import Mode, Provider
from instructor.v2.core.registry import mode_registry
from instructor.v2.providers.openai.handlers import handle_openrouter_structured_outputs
from tests.coverage._openai import chat_completion, tool_call
from tests.v2._answers import Answer

PROVIDERS = (Provider.GROQ, Provider.FIREWORKS, Provider.CEREBRAS, Provider.WRITER)


def test_openrouter_schema_retries_ask_for_json():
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
        assert request["tools"][0]["type"] == "function"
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
