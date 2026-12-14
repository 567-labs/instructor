"""Truncation and retry behavior at the Google GenAI SDK boundary."""

import pytest
from hypothesis import example, given, strategies as st
from pydantic import BaseModel, ValidationError

pytest.importorskip("google.genai")

from google.genai import types

from instructor.v2.core.errors import IncompleteOutputException, ResponseParsingError
from instructor.v2.providers.gemini.utils import reask_genai_tools
from instructor.v2.providers.genai.handlers import GenAIStructuredOutputsHandler, GenAIToolsHandler


class Order(BaseModel):
    drug: str
    dose_mg: int
    contraindications: str | None = None


def response(content: types.Content, reason: types.FinishReason | None = None) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(candidates=[types.Candidate(content=content, finish_reason=reason)])


@pytest.fixture(scope="module", params=[GenAIToolsHandler, GenAIStructuredOutputsHandler])
def handler(request):
    return request.param()


@pytest.mark.parametrize(
    "reason", [types.FinishReason.MAX_TOKENS, types.FinishReason.STOP, types.FinishReason.SAFETY, None]
)
@example(dose=10)
@given(dose=st.integers(1, 20))
def test_terminal_failures_invalidate_even_a_parseable_order(handler, reason, dose):
    """a8fc1988, f539bf2b. A default can hide a field the model never finished emitting."""
    order = Order(drug="warfarin", dose_mg=dose)
    if isinstance(handler, GenAIToolsHandler):
        part = types.Part.from_function_call(name="Order", args=order.model_dump(exclude_unset=True))
    else:
        part = types.Part(text=order.model_dump_json(exclude_unset=True))
    raw = response(types.Content(role="model", parts=[part]), reason)
    if reason in (types.FinishReason.MAX_TOKENS, types.FinishReason.SAFETY):
        with pytest.raises(IncompleteOutputException) as caught:
            handler.parse_response(raw, Order)
        assert caught.value.last_completion is raw
    else:
        assert handler.parse_response(raw, Order) == order


def test_no_candidates_is_a_parsing_failure(handler):
    error = ResponseParsingError if isinstance(handler, GenAIToolsHandler) else ValidationError
    with pytest.raises(error):
        handler.parse_response(types.GenerateContentResponse(candidates=[]), Order)


@pytest.mark.parametrize("preface", [False, True])
def test_retry_replays_the_signed_function_call(preface):
    call = types.Part.from_function_call(name="test_fn", args={"value": 1})
    call.thought_signature = b"sig"
    parts = [types.Part(text="some preface"), call] if preface else [call]
    content = types.Content(role="model", parts=parts)
    original = {"contents": []}
    replay, correction = reask_genai_tools(original, response(content), Exception("boom"))["contents"]
    assert original["contents"] == []
    assert replay is content and replay.parts[-1].thought_signature == b"sig"
    assert correction.role == "user" and correction.parts[0].function_response.name == "test_fn"


@pytest.mark.parametrize("empty", [False, True])
def test_retry_without_function_preserves_any_original_content(empty):
    content = types.Content(role="model", parts=[types.Part(text="no call")])
    turns = reask_genai_tools({}, None if empty else response(content), Exception("boom"))["contents"]
    assert turns[-1].role == "user"
    assert turns[:-1] == ([] if empty else [content])
