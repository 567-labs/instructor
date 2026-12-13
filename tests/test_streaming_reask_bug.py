"""#1991. Streams lack .choices, even when validation fails and triggers a retry."""

from collections.abc import Generator
from unittest.mock import Mock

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
    from tests.coverage._openai import tool_chunks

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
        [chunk] = tool_chunks('{"value":"test"}', name=body["tools"][0]["function"]["name"])
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=f"data: {chunk.model_dump_json()}\n\ndata: [DONE]\n\n",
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


@pytest.mark.parametrize(
    "parts,outcome",
    [
        pytest.param([], [], id="empty"),
        pytest.param(['{"value":', "7}"], "close", id="close"),
        pytest.param(['{"value":', "7}"], [Value.model_construct(value=None), Value(value=7)], id="complete"),
        pytest.param(['{"value":', '"wrong"}'], "invalid", id="invalid-final"),
    ],
)
def test_sync_partial_retry_stream_lifecycle(parts, outcome):
    from instructor.v2.core.retry import retry_sync_v2
    from instructor.v2.dsl.partial import Partial
    from tests.coverage._openai import chat_chunk

    closed = False

    def stream(**_kwargs: object):
        nonlocal closed
        try:
            for part in parts:
                yield chat_chunk({"content": part})
        finally:
            closed = True

    create = Mock(side_effect=stream)
    result = retry_sync_v2(
        create, Partial[Value], Provider.OPENAI, Mode.JSON_SCHEMA, None, 2, (), {"stream": True}, True
    )
    assert isinstance(result, Generator)
    if outcome == "close":
        result.close()
    elif outcome == "invalid":
        assert next(result).value is None
        with pytest.raises(ValidationError):
            next(result)
    else:
        assert list(result) == outcome
    assert closed
    create.assert_called_once()
