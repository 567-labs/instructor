"""Shared chat and strict-schema contracts across OpenAI-compatible providers."""

from copy import deepcopy

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel

from instructor import Mode, Provider
from instructor.core.exceptions import IncompleteOutputException
from instructor.v2.core.registry import mode_registry, normalize_mode
from instructor.v2.providers.openai.handlers import handle_openrouter_structured_outputs
from tests.coverage._openai import chat_completion, tool_call
from tests.v2._answers import Answer
from tests.v2.provider_matrix import PROVIDER_SPECS

ALIASES = (Provider.GROQ, Provider.FIREWORKS, Provider.CEREBRAS)
PROVIDERS = (*ALIASES, Provider.WRITER)


class Address(BaseModel):
    street: str
    city: str | None = None


class User(BaseModel):
    name: str
    address: Address
    tags: list[str] | None = None


@pytest.mark.parametrize("provider", PROVIDERS)
def test_provider_registrations(provider):
    for legacy in PROVIDER_SPECS[provider].legacy_modes:
        assert normalize_mode(provider, legacy) != legacy
        assert mode_registry.is_registered(provider, legacy)
    if provider in ALIASES:
        for mode in (Mode.TOOLS, Mode.MD_JSON):
            alias = mode_registry.get_handlers(provider, mode)
            origin = mode_registry.get_handlers(Provider.OPENAI, mode)
            assert alias.request_handler == origin.request_handler
            assert alias.response_parser == origin.response_parser


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.MD_JSON])
def test_nested_request_and_validated_reply(provider, mode):
    handler = mode_registry.get_handlers(provider, mode)
    turns = [{"role": "system", "content": "Be helpful."}, {"role": "user", "content": "Test"}]
    options = {"messages": turns, "max_tokens": 500, "temperature": 0.7}
    original = deepcopy(options)
    _, request = handler.request_handler(User, options)
    assert options == original
    assert request["max_tokens"] == 500 and request["temperature"] == 0.7
    if mode is Mode.TOOLS:
        assert request["tools"][0]["type"] == "function"
        reply = chat_completion(tool_calls=[tool_call("Answer", {"answer": 21})])
    else:
        system = request["messages"][0]
        assert system["role"] == "system"
        assert "Be helpful." in system["content"] and "json_schema" in system["content"]
        reply = chat_completion(content='{"answer":21}')
    result = handler.response_parser(reply, Answer, validation_context={"scale": 2}, strict=True)
    assert result.answer == 42
    reply.choices[0].finish_reason = "length"
    with pytest.raises(IncompleteOutputException):
        handler.response_parser(reply, Answer)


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
