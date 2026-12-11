"""Cohere registry contracts for V1 chat_history and V2 messages, without the SDK."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from hypothesis import given, strategies as st

from instructor import Mode, Provider
from instructor.v2 import from_cohere
from instructor.v2.core.errors import ResponseParsingError
from instructor.v2.core.registry import mode_registry, normalize_mode
from instructor.v2.providers.cohere.handlers import (
    CohereJSONSchemaHandler,
    CohereMDJSONHandler,
    CohereToolsHandler,
    _convert_messages_to_cohere_v1,
    _convert_messages_to_cohere_v2,
    _detect_client_version,
    _extract_text_from_response,
)
from tests.v2._answers import Answer, Person

MODES = [Mode.TOOLS, Mode.JSON_SCHEMA, Mode.MD_JSON]


def response(text, v1):
    if v1:
        return SimpleNamespace(text=text)
    part = SimpleNamespace(type="text", text=text)
    return SimpleNamespace(message=SimpleNamespace(content=[part]))


@pytest.mark.parametrize(
    "mode,alias,handler",
    [
        (Mode.TOOLS, Mode.COHERE_TOOLS, CohereToolsHandler),
        (Mode.JSON_SCHEMA, Mode.COHERE_JSON_SCHEMA, CohereJSONSchemaHandler),
        (Mode.MD_JSON, Mode.MD_JSON, CohereMDJSONHandler),
    ],
)
def test_registry_and_empty_input(mode, alias, handler):
    assert callable(from_cohere)
    for key in (mode, alias):
        assert normalize_mode(Provider.COHERE, key) is mode
        assert mode_registry.is_registered(Provider.COHERE, key)
        assert mode_registry.get_handler_class(Provider.COHERE, key) is handler
    assert handler().prepare_request(None, {"messages": []}) == (None, {"messages": []})
    assert handler().prepare_request(Answer, {"messages": []})[0] is not None


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("v1", [True, False])
def test_prompts_preserve_nested_optional_fields_and_caller_turns(mode, v1):
    options = (
        {"message": "question", "chat_history": [{"role": "user", "message": "hello"}]}
        if v1
        else {"messages": [{"role": "user", "content": "question"}]}
    )
    options = {**options, "max_tokens": 123}
    before = deepcopy(options)
    handler = mode_registry.get_handlers(Provider.COHERE, mode)
    assert handler.request_handler(None, options) == (None, options)
    model, request = handler.request_handler(Person, options)
    assert model is not None and request["max_tokens"] == 123 and options == before
    if mode is Mode.JSON_SCHEMA:
        assert request["response_format"] == {"type": "json_object", "schema": Person.model_json_schema()}
    elif mode is Mode.TOOLS:
        turns = request["chat_history"] if v1 else request["messages"]
        assert len(turns) == 2
        prompt = turns[0]["message" if v1 else "content"]
        assert all(part in prompt for part in ("Extract a valid Person", "address", "age"))
    else:
        prompt = request["message"] if v1 else request["messages"][-1]["content"]
        assert all(part in prompt for part in ("question", "markdown code block", "Schema:"))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("v1", [True, False])
@given(st.integers(-(10**5), 10**5), st.booleans())
def test_parse_text_blocks_markdown_and_tool_parameters(mode, v1, number, strict):
    data = {"answer": number}
    text = json.dumps(data)
    shapes = [response(text, v1)]
    assert _extract_text_from_response(shapes[0]) == text
    if mode is Mode.MD_JSON:
        shapes.append(response(f"```json\n{text}\n```", v1))
    if mode is Mode.TOOLS and v1:
        shapes.append(SimpleNamespace(tool_calls=[SimpleNamespace(parameters=data)]))
    for raw in shapes:
        result = mode_registry.get_handlers(Provider.COHERE, mode).response_parser(
            raw, Answer, validation_context={"scale": 3}, strict=strict
        )
        assert isinstance(result, Answer) and result.answer == 3 * number


@pytest.mark.parametrize("mode", MODES)
@given(st.text(max_size=45), st.text(max_size=45), st.booleans())
def test_reask_preserves_history_failed_text_and_error(mode, text, error, history):
    """0beedc3f. The new retry turn belongs to the correct version-specific history."""
    handler = mode_registry.get_handlers(Provider.COHERE, mode)
    previous = [{"role": "user", "message": "previous"}] if history else []
    options = {"message": "question", **({"chat_history": previous} if history else {})}
    v1 = handler.reask_handler(options, response(text, True), ValueError(error))
    assert v1["chat_history"] == [*previous, {"role": "user", "message": "question"}]
    turns = [{"role": "user", "content": "question"}]
    v2 = handler.reask_handler({"messages": turns}, response(text, False), ValueError(error))
    assert v2["messages"] == [*turns, {"role": "user", "content": v1["message"]}]
    assert error in v1["message"] and text in v1["message"]


@given(st.sets(st.sampled_from(["messages", "chat_history", "message"])), st.sampled_from([None, "v1", "v2"]))
def test_version_precedence(keys, override):
    """81ca8395. Explicit version wins. V2 messages outrank V1 history."""
    options = dict.fromkeys(keys, [])
    options["_cohere_client_version"] = override
    expected = override or ("v2" if not keys or "messages" in keys else "v1")
    assert _detect_client_version(options) == expected


@given(st.lists(st.text(max_size=24), min_size=1, max_size=8))
def test_v1_splits_the_last_turn_and_both_versions_remove_internal_options(texts):
    turns = [{"role": "user" if i % 2 == 0 else "assistant", "content": v} for i, v in enumerate(texts)]
    options = {"messages": turns, "strict": True, "model_name": "local", "_cohere_client_version": "v2"}
    v1 = _convert_messages_to_cohere_v1(options)
    history = [{"role": m["role"], "message": m["content"]} for m in turns[:-1]]
    assert v1 == {"model": "local", "chat_history": history, "message": texts[-1]}
    assert _convert_messages_to_cohere_v2(options) == {"model": "local", "messages": turns}


def test_unsupported_shapes():
    assert "messages" not in _convert_messages_to_cohere_v2({})
    with pytest.raises(ResponseParsingError):
        _extract_text_from_response(object())


@given(st.text(max_size=35))
def test_cohere_markdown_keeps_nontext_blocks_and_cache_metadata(text):
    image = {"type": "image_url", "image_url": {"url": "https://example.org/picture"}}
    content = [image, {"type": "text", "text": text, "meta": 42}]
    turns = [{"role": "user", "content": content}]
    _, request = CohereMDJSONHandler().prepare_request(Answer, {"messages": turns})
    media, prompt = request["messages"][-1]["content"]
    assert media == image and prompt["meta"] == 42
    assert prompt["text"].startswith(text + "\n\nReturn") and content[1]["text"] == text
