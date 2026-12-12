"""Contracts for the original schema decorators and completion parser."""

import json

import pytest
from anthropic.types import TextBlock
from hypothesis import given, strategies as st
from pydantic import BaseModel, ValidationError

from instructor import Mode, OpenAISchema, Provider, ResponseSchema, openai_schema, response_schema
from instructor.core.exceptions import IncompleteOutputException, InstructorError
from tests.coverage._anthropic import message
from tests.coverage._openai import chat_completion, tool_call


class Answer(ResponseSchema):
    data: str


@pytest.mark.parametrize("decorate", [openai_schema, response_schema])
def test_both_decorators_preserve_user_methods_and_require_models(decorate):
    class Frame(BaseModel):
        """A data frame."""

        columns: list[str]

        def size(self):
            return len(self.columns)

    wrapped = decorate(Frame)
    assert issubclass(wrapped, Frame) and issubclass(wrapped, ResponseSchema)
    assert wrapped.openai_schema["name"] == "Frame"
    assert wrapped.openai_schema["description"] == "A data frame."
    assert callable(wrapped.from_response)
    assert wrapped(columns=["col"]).size() == 1
    with pytest.raises(TypeError, match="must be a subclass of pydantic.BaseModel"):
        decorate(object)


def test_legacy_base_supplies_a_description_without_a_docstring():
    assert OpenAISchema is ResponseSchema
    assert Answer.openai_schema["description"] == (
        "Correctly extracted `Answer` with all the required parameters with correct types"
    )


@pytest.mark.parametrize("legacy", [False, True])
@given(data=st.text(max_size=24))
def test_length_takes_precedence_even_when_the_payload_is_valid(legacy, data):
    """877f57a2, c80dd23e, 8c3d49a9, cc679553. Both SDK formats reject truncation with the raw completion."""
    body = json.dumps({"data": data})
    reply = (
        chat_completion(function_call=("Answer", body))
        if legacy
        else chat_completion(tool_calls=[tool_call("Answer", body)])
    )
    assert Answer.from_response(reply, mode=Mode.TOOLS).data == data
    reply.choices[0].finish_reason = "length"
    with pytest.raises(IncompleteOutputException) as failure:
        Answer.from_response(reply, mode=Mode.TOOLS)
    assert isinstance(failure.value, InstructorError) and failure.value.last_completion is reply


@given(st.integers(0, 31))
def test_anthropic_preserves_escaped_controls_and_only_relaxes_raw_controls_when_requested(code):
    value = f"before{chr(code)}after"
    escaped = message(TextBlock(type="text", text=json.dumps({"data": value})))
    assert Answer.from_response(escaped, mode=Mode.JSON, provider=Provider.ANTHROPIC, strict=True).data == value
    raw = message(TextBlock(type="text", text='{"data":"' + value + '"}'))
    assert Answer.from_response(raw, mode=Mode.JSON, provider=Provider.ANTHROPIC, strict=False).data == value
    with pytest.raises(ValidationError) as failure:
        Answer.from_response(raw, mode=Mode.JSON, provider=Provider.ANTHROPIC, strict=True)
    (error,) = failure.value.errors()
    assert error["type"] == "json_invalid" and "control character" in error["msg"]


@given(st.text(min_size=1, max_size=24))
def test_refusal_wins_over_valid_tools_but_the_attribute_is_optional(reason):
    """06fc5a38. Gateways can omit refusal entirely."""
    reply = chat_completion(refusal=reason, tool_calls=[tool_call("Answer", {"data": "ok"})])
    with pytest.raises(AssertionError) as failure:
        Answer.from_response(reply, mode=Mode.TOOLS)
    assert str(failure.value) == f"Unable to generate a response due to {reason}"
    reply.choices[0].message.refusal = None
    assert Answer.from_response(reply, mode=Mode.TOOLS).data == "ok"
    del reply.choices[0].message.refusal
    assert Answer.from_response(reply, mode=Mode.TOOLS).data == "ok"
