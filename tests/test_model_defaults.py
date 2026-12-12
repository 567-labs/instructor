"""Offline regression tests for public model defaults."""

from __future__ import annotations

from inspect import signature
from typing import Any, Literal

import pytest
from hypothesis import example, given, settings, strategies as st
from openai import OpenAI

import instructor
from instructor.batch.request import BatchRequest
from instructor.validation.llm_validators import llm_validator
from tests import openai_http as httpx
from tests._models import Answer as Result, turn

CURRENT_DEFAULT_MODEL = "gpt-6-luna"


def test_validator_default_model():
    assert signature(llm_validator).parameters["model"].default == CURRENT_DEFAULT_MODEL


@pytest.mark.parametrize(
    ("mode", "request_options", "expected"),
    [
        (instructor.Mode.TOOLS, {"max_tokens": 40}, "none"),
        (instructor.Mode.TOOLS, {"max_completion_tokens": 80, "max_tokens": 40}, "none"),
        (instructor.Mode.JSON_SCHEMA, {"temperature": 0}, "none"),
        (instructor.Mode.JSON_SCHEMA, {"top_p": 0.9}, "none"),
        (instructor.Mode.JSON_SCHEMA, {}, None),
        (instructor.Mode.TOOLS, {"reasoning_effort": "low"}, "low"),
    ],
)
def test_luna_chat_reasoning_defaults(
    mode: Literal[instructor.Mode.TOOLS, instructor.Mode.JSON_SCHEMA],
    request_options: dict[str, Any],
    expected: str | None,
) -> None:
    bodies = []

    transport = httpx.MockTransport(httpx.chat_reply(bodies, Result(value=7)))
    with OpenAI(api_key="local", http_client=httpx.Client(transport=transport)) as sdk:
        client = instructor.from_openai(sdk, mode=mode, model=CURRENT_DEFAULT_MODEL)
        result = client.create(response_model=Result, messages=turn("Return 7."), max_retries=0, **request_options)
    assert result.model_dump() == {"value": 7}
    [body] = bodies
    assert body.get("reasoning_effort") == expected
    assert body["model"] == CURRENT_DEFAULT_MODEL and "max_tokens" not in body
    limit = request_options.get("max_completion_tokens", request_options.get("max_tokens"))
    assert body.get("max_completion_tokens") == limit


@example(limit=128)
@given(limit=st.integers(1, 2**20))
def test_new_batch_defaults_use_supported_parameters(limit: int) -> None:
    """0acb3a19. Both model families preserve the limit under their supported field names."""
    request = BatchRequest[Result](
        custom_id="record",
        messages=turn("Return 7."),
        response_model=Result,
        model=CURRENT_DEFAULT_MODEL,
        max_tokens=limit,
    )
    openai_body = request.to_openai_format()["body"]
    assert openai_body["max_completion_tokens"] == limit
    assert openai_body["reasoning_effort"] == "none"
    assert "max_tokens" not in openai_body
    anthropic_body = request.model_copy(update={"model": "claude-haiku-5-5"}).to_anthropic_format()["params"]
    assert anthropic_body["max_tokens"] == limit
    assert "temperature" not in anthropic_body
    assert anthropic_body["tool_choice"] == {"type": "tool", "name": "extract_data"}


@example(model=CURRENT_DEFAULT_MODEL, cls=None)
@example(model="gpt-4o-mini", cls=Result)
@settings(max_examples=15)
@given(model=st.from_regex(r"private/[A-Za-z0-9:_-]{1,24}", fullmatch=True), cls=st.just(Result))
def test_raw_and_unlisted_models_keep_the_original_limit(model, cls):
    calls = []
    send = httpx.MockTransport(httpx.chat_reply(calls, Result(value=7)))
    with OpenAI(api_key="local", http_client=httpx.Client(transport=send)) as sdk:
        instructor.from_openai(sdk).create(model=model, response_model=cls, messages=turn("7"), max_tokens=41)
    [body] = calls
    assert body["model"] == model
    assert body["max_tokens"] == 41 and "max_completion_tokens" not in body
