from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given, settings, strategies as st

from instructor import Mode
from instructor.v2.providers.genai.handlers import (
    GenAIStructuredOutputsHandler,
    GenAIToolsHandler,
    reask_genai_structured_outputs,
)


@pytest.fixture(scope="module")
def types():
    return pytest.importorskip("google.genai.types")


@pytest.mark.parametrize("response_kind", ["content", "none", "empty", "no_content", "no_parts", "empty_parts"])
@settings(max_examples=12)
@given(feedback=st.text(min_size=1, max_size=30), signature=st.binary(max_size=24))
def test_reask_genai_structured_outputs_appends_user_error(types, response_kind, feedback, signature):
    """865074a1. An empty or missing response must still allow corrective feedback."""
    original_content = types.UserContent(parts=[types.Part.from_text(text="hello")])
    kwargs = {"contents": [original_content]}
    model_content = types.ModelContent(parts=[types.Part(text='{"bad": true}', thought_signature=signature)])
    response = {
        "content": types.GenerateContentResponse(candidates=[types.Candidate(content=model_content)]),
        "none": None,
        "empty": types.GenerateContentResponse(candidates=[]),
        "no_content": types.GenerateContentResponse(candidates=[types.Candidate()]),
        "no_parts": types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model"))]),
        "empty_parts": types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model", parts=[]))]
        ),
    }[response_kind]

    result = reask_genai_structured_outputs(kwargs, response, ValueError(feedback))

    assert result["contents"][-1].role == "user"
    assert result is not kwargs
    assert kwargs["contents"] == [original_content]
    assert result["contents"] is not kwargs["contents"]
    assert result["contents"][0] is original_content
    if response_kind == "content":
        assert [content.role for content in result["contents"]] == ["user", "model", "user"]
        assert result["contents"][-2] is model_content
        assert result["contents"][-2].parts[0].thought_signature == signature
    else:
        assert len(result["contents"]) == 2

    retried = GenAIStructuredOutputsHandler(mode=Mode.JSON).handle_reask(result, response, ValueError("still invalid"))
    assert retried["contents"] is not result["contents"]
    assert retried["contents"][-1].role == "user"
    assert feedback in result["contents"][-1].parts[0].text
    assert "still invalid" in retried["contents"][-1].parts[0].text


def test_raw_request_converts_inline_media_and_uses_system_config():
    model, request = GenAIToolsHandler().prepare_request(
        None,
        {"messages": ["data:image/png;base64,QQ=="], "system": "rules", "autodetect_images": True, "temperature": 0.2},
    )
    assert model is None and request["contents"][0].parts[0].inline_data.data == b"A"
    assert request["config"].system_instruction == "rules" and request["config"].temperature == 0.2
    assert set(request) == {"config", "contents"}


@given(st.one_of(st.text(), st.integers(), st.none()))
def test_structured_output_unwraps_a_custom_adapter(value):
    from types import SimpleNamespace

    from instructor.v2.dsl.simple_type import AdapterBase

    class Custom(AdapterBase):
        content: Any

    raw = SimpleNamespace(text=Custom(content=value).model_dump_json())
    assert GenAIStructuredOutputsHandler().parse_response(raw, Custom) == value
