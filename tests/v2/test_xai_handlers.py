"""Test xAI response shapes and the direct registry interface without network calls."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from hypothesis import given, strategies as st

from instructor import Mode, Provider
from instructor.v2.core.registry import mode_registry
from tests.v2._answers import Answer, Person

EMPTY_ERRORS = {
    Mode.TOOLS: "No tool calls returned",
    Mode.MD_JSON: "Could not extract JSON",
    Mode.JSON_SCHEMA: "Could not parse",
}


@pytest.mark.parametrize("mode", EMPTY_ERRORS)
@pytest.mark.parametrize("system", [False, True])
def test_request_preserves_input_and_adds_the_mode_schema(mode, system):
    handler = mode_registry.get_handlers(Provider.XAI, mode)
    turns = [{"role": "system", "content": "helpful"}] if system else []
    turns.append({"role": "user", "content": "extract"})
    original = {"messages": turns, "max_tokens": 500, "temperature": 0.7}
    before = deepcopy(original)
    assert handler.request_handler(None, original) == (None, original)
    model, request = handler.request_handler(Person, original)
    assert original == before and model is not None
    assert (request["max_tokens"], request["temperature"]) == (500, 0.7)
    if mode is Mode.MD_JSON:
        assert model is Person
        first = request["messages"][0]
        assert first["role"] == "system" and "json_schema" in first["content"]
        assert ("helpful" in first["content"]) == system
        assert any("json codeblock" in row["content"].lower() for row in request["messages"])
    elif mode is Mode.JSON_SCHEMA:
        assert model is Person
        assert request["_xai_json_schema"] == {"name": "Person", "schema": Person.model_json_schema()}
    else:
        tool = request["_xai_tool"]
        assert tool["name"] == "Person" and tool["parameters"]["required"] == ["address"]
        assert "address" in tool["parameters"]["properties"]


@pytest.mark.parametrize("mode", EMPTY_ERRORS)
@given(st.integers(-(10**5), 10**5), st.booleans())
def test_all_supported_text_and_tool_shapes(mode, number, strict):
    data = {"answer": number}
    text = json.dumps(data)
    shapes = [SimpleNamespace(text=text), SimpleNamespace(content=text), SimpleNamespace(content=[text])]
    if mode is not Mode.JSON_SCHEMA:
        shapes.append(SimpleNamespace(text=f"```json\n{text}\n```"))
    if mode is Mode.TOOLS:
        for args in (text, data):
            fn = SimpleNamespace(name="Answer", arguments=args)
            shapes.append(SimpleNamespace(tool_calls=[SimpleNamespace(function=fn)]))
    parse = mode_registry.get_handlers(Provider.XAI, mode).response_parser
    for raw in shapes:
        result = parse(raw, Answer, validation_context={"scale": 3}, strict=strict)
        assert isinstance(result, Answer) and result.answer == 3 * number
        assert vars(result)["_raw_response"] is raw


def test_schema_tuple_keeps_both_identities():
    raw, parsed = object(), Answer(answer=10)
    parser = mode_registry.get_handlers(Provider.XAI, Mode.JSON_SCHEMA).response_parser
    assert parser((raw, parsed), Answer) is parsed
    assert vars(parsed)["_raw_response"] is raw


@pytest.mark.parametrize("mode", EMPTY_ERRORS)
def test_missing_answer_and_direct_reask(mode):
    handler = mode_registry.get_handlers(Provider.XAI, mode)
    with pytest.raises(ValueError, match=EMPTY_ERRORS[mode]):
        handler.response_parser(SimpleNamespace(), Answer)
    turns = [{"role": "user", "content": "extract"}]
    original = {"messages": turns}
    result = handler.reask_handler(original, SimpleNamespace(text="bad"), ValueError("invalid answer"))
    # Direct legacy handlers return a shallow copy. Public retries isolate this list.
    assert result is not original and result["messages"] is turns
    roles = ["user", "assistant", "user"] if mode is Mode.TOOLS else ["user", "user"]
    assert [row["role"] for row in turns] == roles
    assert "Validation Error" in turns[-1]["content"] and "invalid answer" in turns[-1]["content"]
