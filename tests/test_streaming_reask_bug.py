"""Test for streaming reask bug fix.

Bug: When using streaming mode with max_retries > 1, if validation fails,
the reask handlers crash with "'Stream' object has no attribute 'choices'"
because they expect a ChatCompletion but receive a Stream object.

GitHub Issue: https://github.com/jxnl/instructor/issues/1991
"""

from collections.abc import Generator
from typing import Any

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel, ValidationError, field_validator

from instructor import Mode, Provider
from instructor.processing.response import handle_reask_kwargs
from tests._models import turn
from tests.v2._answers import Value


@pytest.mark.parametrize(
    "provider,mode", [(Provider.OPENAI, Mode.TOOLS), (Provider.ANTHROPIC, Mode.TOOLS), (Provider.OPENAI, Mode.MD_JSON)]
)
@given(missing=st.booleans(), prompt=st.text(max_size=80))
def test_1991_retry_without_a_message_preserves_the_prompt(provider, mode, missing, prompt):
    with pytest.raises(ValidationError) as error:
        Value.model_validate({"value": "invalid"})
    messages = turn(prompt)
    result = handle_reask_kwargs(
        kwargs={"messages": messages},
        provider=provider,
        mode=mode,
        response=None if missing else iter(()),
        exception=error.value,
    )
    assert result["messages"][0] == {"role": "user", "content": prompt}
    assert len(result["messages"]) > 1


def test_streaming_retry_exhaustion_preserves_validation_error():
    import json

    from openai import OpenAI

    import instructor
    from instructor.core.exceptions import InstructorRetryException
    from tests import openai_http as httpx

    class ImpossibleModel(BaseModel):
        value: str

        @field_validator("value")
        @classmethod
        def always_fail(cls, _value: str) -> str:
            raise ValueError("controlled invalid value")

    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        call = {
            "index": 0,
            "id": "call_1",
            "type": "function",
            "function": {"name": body["tools"][0]["function"]["name"], "arguments": '{"value":"test"}'},
        }
        chunk = {
            "id": "chatcmpl-local",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "local",
            "choices": [{"index": 0, "delta": {"tool_calls": [call]}}],
        }
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
        )

    transport = httpx.MockTransport(respond)
    with OpenAI(api_key="local", http_client=httpx.Client(transport=transport)) as sdk:
        client = instructor.from_openai(sdk)
        with pytest.raises(InstructorRetryException) as caught:
            list(
                client.chat.completions.create_partial(
                    model="local", max_retries=2, messages=turn("test"), response_model=ImpossibleModel
                )
            )
    assert len(requests) == caught.value.n_attempts == 3
    assert isinstance(caught.value.__cause__, ValidationError)
    assert "controlled invalid value" in str(caught.value.__cause__)


@pytest.mark.parametrize("outcome", ["empty", "close", "complete", "invalid-final"])
def test_sync_partial_retry_stream_lifecycle(outcome: str) -> None:
    from types import SimpleNamespace

    import instructor
    from instructor.v2.core.providers import Provider
    from instructor.v2.core.retry import retry_sync_v2
    from instructor.v2.dsl.partial import Partial

    class Result(BaseModel):
        value: int

    closed = False
    calls = 0

    def stream():
        nonlocal closed
        try:
            if outcome == "empty":
                return
            for content in ('{"value":', '"wrong"}' if outcome == "invalid-final" else "7}"):
                yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content))])
        finally:
            closed = True

    def create(**_kwargs: Any):
        nonlocal calls
        calls += 1
        return stream()

    result = retry_sync_v2(
        create, Partial[Result], Provider.OPENAI, instructor.Mode.JSON_SCHEMA, None, 2, (), {"stream": True}, True
    )
    assert isinstance(result, Generator)
    if outcome == "close":
        result.close()
    elif outcome == "invalid-final":
        assert next(result).value is None
        with pytest.raises(ValidationError):
            next(result)
    else:
        assert list(result) == ([] if outcome == "empty" else [Result.model_construct(value=None), Result(value=7)])
    assert closed and calls == 1
