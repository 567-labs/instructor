from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from google.genai import types
from hypothesis import example, given, settings, strategies as st

from instructor.v2.dsl.partial import PartialBase
from instructor.v2.providers.gemini import templating
from instructor.v2.providers.genai import utils
from instructor.v2.providers.genai.handlers import GenAIStructuredOutputsHandler, GenAIToolsHandler
from tests._models import Answer, turn


@given(st.permutations(["string", "boolean", "integer", "number"]), st.lists(st.text(max_size=16), max_size=8))
@example(["string", "number", "integer", "boolean"], ["ready", "done"])
def test_google_flattens_only_optional_unions(kinds, labels):
    score = {"anyOf": [{"type": k} for k in kinds[:2]]}
    count = {"anyOf": [{"type": k} for k in kinds[2:]]}
    status = {"type": "string", "enum": labels}
    optional = {"anyOf": [{"type": kinds[0]}, {"type": "null"}]}
    props = dict(score=score, count=count, status=status, optional=optional)
    expected = dict(props, optional=dict(type=kinds[0], nullable=True), status=dict(status, format="enum"))
    obj = dict(type="object", properties=props, required=["status", "optional", "score"])
    assert utils.map_to_gemini_function_schema(obj) == dict(obj, properties=expected)


@pytest.mark.parametrize(
    "message,error,reason",
    [
        ({}, AssertionError, "role and content"),
        ({"role": "user"}, AssertionError, "role and content"),
        ({"content": "hi"}, AssertionError, "role and content"),
        ({"role": "unknown", "content": "hi"}, ValueError, "Unsupported role: unknown"),
        ({"role": "user", "content": [object()]}, ValueError, "Unsupported content item type"),
        ({"role": "user", "content": 42}, ValueError, "Unsupported content type"),
        (42, ValueError, "Unsupported message type"),
    ],
)
def test_genai_rejects_invalid_messages(message, error, reason):
    with pytest.raises(error, match=reason):
        utils.convert_to_genai_messages([message])


@pytest.mark.parametrize("tools", [False, True])
@given(limit=st.integers(1, 1000), explicit=st.booleans())
@settings(max_examples=12)
def test_genai_prepares_raw_and_streaming_requests(tools, limit, explicit):
    """187517bf, d670d1b6, ee7c522f. Raw calls omit a schema. Streaming wraps the model and keeps native settings."""
    prepare = utils.handle_genai_tools if tools else utils.handle_genai_structured_outputs
    options: dict[str, Any] = dict(messages=turn("hello"), generation_config={"max_tokens": limit})
    if explicit:
        options["messages"].append(dict(role="system", content="history"))
        options["system"] = "explicit"
    handler = GenAIToolsHandler() if tools else GenAIStructuredOutputsHandler()
    for make in (prepare, handler.prepare_request):
        model, raw = make(None, {**options, "temperature": 0.2})
        assert model is None and raw["contents"][0].parts[0].text == "hello"
        assert "system" not in raw and "temperature" not in raw
        assert raw["config"].max_output_tokens == limit
        assert raw["config"].system_instruction == ("explicit\n\nhistory\n\n" if explicit else None)
    model, req = prepare(Answer, dict(stream=True, messages=[], config={"thinking_config": {"thinking_budget": limit}}))
    config = req["config"]
    assert model and issubclass(model, PartialBase)
    assert config.thinking_config.thinking_budget == limit and config.system_instruction is None
    if tools:
        declaration = config.tools[0].function_declarations[0]
        assert (
            declaration.name == model.__name__ and declaration.parameters.properties["value"].type is types.Type.INTEGER
        )
        assert config.tool_config.function_calling_config.mode is types.FunctionCallingConfigMode.ANY
    else:
        assert config.response_mime_type == "application/json" and config.response_schema == model.model_json_schema()


def test_genai_tools_preserve_native_models_and_raw_conversion_hook(monkeypatch):
    hook = Mock(return_value={"contents": []})
    monkeypatch.setattr(utils, "handle_genai_message_conversion", hook)
    assert utils.handle_genai_tools(None, {}, True) == (None, hook.return_value)
    hook.assert_called_once_with({}, autodetect_images=True)
    monkeypatch.setattr(types, "GenerateContentConfig", SimpleNamespace)
    _, prepared = utils.handle_genai_tools(Answer, {})
    assert isinstance(prepared["config"].tools[0], types.Tool)
    assert isinstance(prepared["config"].tool_config, types.ToolConfig)


def test_gemini_templating_updates_text_parts_and_preserves_media_parts() -> None:
    media = object()
    message = {"role": "user", "parts": ["hello {{ name }}", media]}

    result = templating.process_message(
        message, {"name": "Gemini"}, lambda text, context: text.replace("{{ name }}", context["name"])
    )

    assert result is message
    assert result["parts"] == ["hello Gemini", media]
    assert templating.process_message({"role": "user"}, {}, lambda text, _: text) == {"role": "user"}
