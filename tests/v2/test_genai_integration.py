"""Signed Google turns and model routing through the public sync and async APIs."""

import json
from itertools import pairwise
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel

from instructor.mode import Mode
from instructor.utils.providers import Provider
from instructor.v2 import from_genai
from instructor.v2.core import mode_registry
from instructor.v2.core.errors import InstructorRetryException
from tests._models import turn
from tests.coverage._streams import async_items, collect_items, resolve
from tests.v2._modes import mode_warning

types = pytest.importorskip("google.genai.types")


class WireResult(BaseModel):
    item_id: str


def wire_response(item_id, signature, mode=Mode.TOOLS):
    thought = types.Part(text="checking", thought=True)
    value = {"item_id": item_id}
    if mode is Mode.TOOLS:
        part = types.Part(function_call=types.FunctionCall(name="WireResult", id=signature.hex(), args=value))
    else:
        part = types.Part(text=json.dumps(value))
    part.thought_signature = signature
    turn = types.Content(role="model", parts=[thought, part])
    return types.GenerateContentResponse(candidates=[types.Candidate(content=turn)])


def client_for(monkeypatch, asynchronous, mode, **methods):
    monkeypatch.setattr("instructor.v2.providers.genai.client.Client", SimpleNamespace)
    endpoint = SimpleNamespace(models=SimpleNamespace(**methods))
    sdk: Any = SimpleNamespace(aio=endpoint) if asynchronous else endpoint
    return from_genai(sdk, mode=mode, use_async=asynchronous, model="gemini-default")


@pytest.mark.parametrize("success", [False, True])
@pytest.mark.parametrize("failures", [1, 3])
@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.JSON])
async def test_retry_budget_and_signed_wire_history(monkeypatch, asynchronous, success, failures, mode):
    bad = [wire_response(None, bytes([i]), mode) for i in range(failures)]
    responses = bad + [wire_response("ok", b"valid", mode)] if success else bad
    generate = (AsyncMock if asynchronous else Mock)(side_effect=responses)
    client = client_for(monkeypatch, asynchronous, mode, generate_content=generate)
    options: dict[str, Any] = dict(messages=turn("pick"), response_model=WireResult, max_retries=len(responses) - 1)
    if success:
        result = await resolve(client.create(**options), asynchronous)
        assert result.item_id == "ok"
    else:
        with pytest.raises(InstructorRetryException) as exc:
            await resolve(client.create(**options), asynchronous)
        assert exc.value.n_attempts == failures
    assert generate.call_count == len(responses)
    histories = [call.kwargs["contents"] for call in generate.call_args_list]
    assert histories[0] == [types.Content(role="user", parts=[types.Part(text="pick")])]
    for i, (before, after) in enumerate(pairwise(histories)):
        *prefix, previous, correction = after
        assert prefix == before and previous == bad[i].candidates[0].content
        assert previous.parts[1].thought_signature == bytes([i])
        assert correction.role == "user"
        (part,) = correction.parts
        if mode is Mode.TOOLS:
            error = part.function_response
            assert (error.name, error.id) == ("WireResult", bytes([i]).hex())
            assert "Validation Error found" in error.response["error"]
        else:
            assert part.function_response is None and "Validation Error found" in part.text


@pytest.mark.parametrize(
    "mode", [Mode.TOOLS, Mode.JSON, Mode.GENAI_TOOLS, Mode.GENAI_JSON, Mode.GENAI_STRUCTURED_OUTPUTS]
)
async def test_raw_calls_route_streams_and_model_overrides(monkeypatch, asynchronous, mode):
    response = wire_response("ok", b"valid")
    mock = AsyncMock if asynchronous else Mock
    generate = mock(return_value=response)
    stream = mock(return_value=async_items([response]) if asynchronous else iter([response]))
    with mode_warning(mode):
        client = client_for(monkeypatch, asynchronous, mode, generate_content=generate, generate_content_stream=stream)
        assert mode_registry.is_registered(Provider.GENAI, mode)
    assert client.mode is (Mode.TOOLS if mode in (Mode.TOOLS, Mode.GENAI_TOOLS) else Mode.JSON)
    create = client.chat.completions.create
    assert await resolve(create(response_model=None, messages=turn("Ping")), asynchronous) is response
    template = types.Content(role="user", parts=[types.Part(text="{{ prompt }}")])
    call = create(response_model=None, model="override", stream=True, messages=[template], context={"prompt": "Ping"})
    chunks = await resolve(call, asynchronous)
    assert await collect_items(chunks, asynchronous) == [response]
    assert template.parts[0].text == "{{ prompt }}"
    contents = [types.Content(role="user", parts=[types.Part(text="Ping")])]
    generate.assert_called_once_with(model="gemini-default", contents=contents)
    stream.assert_called_once_with(model="override", contents=contents)
