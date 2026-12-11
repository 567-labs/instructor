"""Mistral registry contracts that also run without the Mistral SDK."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from hypothesis import given, strategies as st

from instructor import Mode, Provider
from instructor.v2 import from_mistral
from instructor.v2.core.errors import IncompleteOutputException, ResponseParsingError
from instructor.v2.core.registry import mode_registry, normalize_mode
from instructor.v2.providers.mistral.handlers import MistralJSONSchemaHandler, MistralMDJSONHandler, MistralToolsHandler
from tests.v2._answers import Answer, Person

MODES = [Mode.TOOLS, Mode.JSON_SCHEMA, Mode.MD_JSON]


def response(content, *, tools=False, reason="stop"):
    call = SimpleNamespace(id="call", function=SimpleNamespace(name="Answer", arguments=content))
    message = SimpleNamespace(role="assistant", tool_calls=[call] if tools else None, content=content)
    message.model_dump = lambda: {"tool_calls": [{"id": call.id, "function": vars(call.function)}]}
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason=reason, message=message)])


@pytest.mark.parametrize(
    "mode,alias,handler",
    [
        (Mode.TOOLS, Mode.MISTRAL_TOOLS, MistralToolsHandler),
        (Mode.JSON_SCHEMA, Mode.MISTRAL_STRUCTURED_OUTPUTS, MistralJSONSchemaHandler),
        (Mode.MD_JSON, Mode.MD_JSON, MistralMDJSONHandler),
    ],
)
def test_registry_and_passthrough(mode, alias, handler):
    assert callable(from_mistral)
    for key in (mode, alias):
        assert normalize_mode(Provider.MISTRAL, key) is mode
        assert mode_registry.is_registered(Provider.MISTRAL, key)
        assert mode_registry.get_handler_class(Provider.MISTRAL, key) is handler
    original = {"messages": [{"role": "user", "content": "hi"}]}
    assert handler().prepare_request(None, original) == (None, original)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("strict", [True, False])
@given(st.integers(-(10**5), 10**5))
def test_all_encodings_run_contextual_validators(mode, strict, number):
    parse = mode_registry.get_handlers(Provider.MISTRAL, mode).response_parser
    data = {"answer": number}
    text = json.dumps(data)
    formats = [text]
    if mode is Mode.TOOLS:
        formats.append(data)
    if mode is Mode.MD_JSON:
        formats.append(f"```json\n{text}\n```")
    for content in formats:
        raw = response(content, tools=mode is Mode.TOOLS)
        result = parse(raw, Answer, validation_context={"scale": 2}, strict=strict)
        assert isinstance(result, Answer)
        assert result.answer == number * 2
        assert vars(result)["_raw_response"] is raw


@pytest.mark.parametrize("mode", MODES)
def test_truncated_answers_are_always_rejected(mode):
    raw = response('{"answer": 1}', tools=mode is Mode.TOOLS, reason="length")
    with pytest.raises(IncompleteOutputException) as error:
        mode_registry.get_handlers(Provider.MISTRAL, mode).response_parser(raw, Answer)
    assert error.value.last_completion is raw


@pytest.mark.parametrize("mode", MODES)
def test_reask_with_and_without_tool_calls(mode):
    handler = mode_registry.get_handlers(Provider.MISTRAL, mode)
    turns = [{"role": "user", "content": "extract"}]
    for tools in [True, False] if mode is Mode.TOOLS else [False]:
        raw = response('{"answer":"bad"}', tools=tools)
        if mode is Mode.TOOLS and not tools:
            with pytest.raises(ResponseParsingError, match="No tool calls found"):
                handler.response_parser(raw, Answer)
        result = handler.reask_handler({"messages": turns}, raw, ValueError("bad score"))["messages"]
        assert len(turns) == 1
        assert [row["role"] for row in result] == ["user", "assistant", "tool" if tools else "user"]
        assert "Validation Error" in result[-1]["content"] and "bad score" in result[-1]["content"]


def test_tools_schema_preserves_nested_optional_fields_and_generation_options():
    original = {"messages": [], "temperature": 0.7, "max_tokens": 500}
    before = deepcopy(original)
    model, request = MistralToolsHandler().prepare_request(Person, original)
    assert original == before and request.items() >= original.items()
    assert model is not None and request["tool_choice"] == "any"
    (tool,) = request["tools"]
    assert tool["type"] == "function"
    params = tool["function"]["parameters"]
    assert params["required"] == ["address"]
    assert params["properties"].keys() == {"address", "age"}


@pytest.mark.parametrize("system", [None, "helpful", [{"type": "text", "text": "helpful"}]])
def test_markdown_prepends_or_extends_system_prompt(system):
    turns = [] if system is None else [{"role": "system", "content": system}]
    turns.append({"role": "user", "content": "extract"})
    before = deepcopy(turns)
    model, request = MistralMDJSONHandler().prepare_request(Answer, {"messages": turns})
    first = request["messages"][0]
    assert turns == before and model is Answer
    assert first["role"] == "system" and "json_schema" in str(first["content"])
    if system:
        assert "helpful" in str(first["content"])
