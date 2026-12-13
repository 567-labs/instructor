"""Retry feedback, raw completions and hooks must stay local to each call."""

from typing import Any

import pytest
from hypothesis import given, strategies as st
from openai.types.chat import ChatCompletion
from pydantic import BaseModel, ValidationError, create_model, field_validator
from pydantic_core import PydanticCustomError

from instructor import AsyncInstructor, Instructor, patch
from instructor.v2.core.feedback import _summary
from instructor.v2.core.hooks import Hooks
from tests.coverage._openai import chat_completion, tool_call
from tests.coverage._streams import mock_call, resolve


@pytest.mark.parametrize("feedback,detail", [("full", "bad-value"), ("compact", "content (int_type)")])
async def test_retry_captures_latest_scalar_completion(asynchronous, feedback, detail):
    replies = iter(["bad-value", 42])
    errors: list[Exception] = []
    hooks = Hooks()
    hooks.on("parse:error", errors.append)

    def create(**kwargs: Any) -> ChatCompletion:
        assert "validation_feedback" not in kwargs
        name = kwargs["tools"][0]["function"]["name"]
        raw = chat_completion(tool_calls=[tool_call(name, {"content": next(replies)}, "a")])
        raw.id = str(send.call_count)
        return raw

    send = mock_call(asynchronous, spec_set=[], side_effect=create)
    client = (AsyncInstructor if asynchronous else Instructor)(None, patch(create=send))
    call = client.create_with_completion([], int, hooks=hooks, validation_feedback=feedback)
    result, raw = await resolve(call, asynchronous)
    assert (result, raw.id) == (42, "2")
    [error] = errors
    assert isinstance(error, ValidationError)
    assert "bad-value" in str(error)
    assert len(hooks._handlers) == 1
    correction = send.call_args.kwargs["messages"][-1]
    assert correction["tool_call_id"] == "a"
    assert ("bad-value" in correction["content"]) == (feedback == "full")
    assert detail in correction["content"]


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
