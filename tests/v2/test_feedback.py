"""Retry feedback, raw completions and hooks must stay local to each call."""

from typing import Any, Literal

import pytest
from hypothesis import given, strategies as st
from openai.types.chat import ChatCompletion
from pydantic import BaseModel, ValidationError, create_model, field_validator
from pydantic_core import PydanticCustomError

from instructor import AsyncInstructor, Instructor, patch
from instructor.v2.core.feedback import _summary
from instructor.v2.core.hooks import Hooks
from tests.coverage._openai import chat_completion, tool_call


@pytest.mark.parametrize("feedback", ["full", "compact"])
async def test_retry_captures_latest_scalar_completion(
    asynchronous: bool, feedback: Literal["full", "compact"]
) -> None:
    calls = []
    errors: list[Exception] = []
    hooks = Hooks()
    hooks.on("parse:error", errors.append)

    def create(**kwargs: Any) -> ChatCompletion:
        assert "validation_feedback" not in kwargs
        calls.append(kwargs)
        name = kwargs["tools"][0]["function"]["name"]
        value = 42 if len(calls) > 1 else "bad-value"
        raw = chat_completion(tool_calls=[tool_call(name, {"content": value}, "a")])
        raw.id = str(len(calls))
        return raw

    async def create_async(**kwargs: Any) -> ChatCompletion:
        return create(**kwargs)

    if asynchronous:
        client = AsyncInstructor(None, patch(create=create_async))
        result, raw = await client.create_with_completion([], int, hooks=hooks, validation_feedback=feedback)
    else:
        client = Instructor(None, patch(create=create))
        result, raw = client.create_with_completion([], int, hooks=hooks, validation_feedback=feedback)
    assert result == 42 and raw.id == "2"
    assert isinstance(errors[0], ValidationError) and "bad-value" in str(errors[0])
    assert len(hooks._handlers) == 1
    correction = calls[1]["messages"][-1]
    assert correction["tool_call_id"] == "a"
    assert ("bad-value" in correction["content"]) == (feedback == "full")
    if feedback == "compact":
        assert "content (int_type)" in correction["content"]


class Private(BaseModel):
    values: dict[str, int]
    code: str

    @field_validator("code")
    @classmethod
    def invalid(cls, value: str) -> str:
        # A custom validator can accidentally put user input in both fields.
        raise PydanticCustomError(value, value)  # ty: ignore[invalid-argument-type]


@given(st.text(min_size=1, max_size=80))
def test_user_controlled_keys_codes_and_messages_are_excluded(suffix):
    secret = "private-" + suffix
    with pytest.raises(ValidationError) as failure:
        Private.model_validate({"values": {secret: secret}, "code": secret})
    assert _summary(failure.value, Private) == (
        "Return the complete result matching the schema. Correct values (int_parsing), code (invalid)."
    )


def test_feedback_is_bounded_even_for_unknown_errors_and_many_fields():
    fields: dict[str, Any] = {f"field_{i}": (int, ...) for i in range(20)}
    model = create_model("Many", **fields)
    with pytest.raises(ValidationError) as failure:
        model.model_validate({})
    assert _summary(failure.value, model).count("(missing)") == 6
    assert "secret" not in _summary(ValueError("secret"), model)
    assert "(missing)" in _summary(failure.value, None)


def test_unknown_feedback_rejected_before_provider_call():
    create: Any = patch(create=lambda **_kw: pytest.fail("Unexpected request"))
    with pytest.raises(ValueError, match="validation_feedback"):
        create(response_model=int, validation_feedback="unknown")
