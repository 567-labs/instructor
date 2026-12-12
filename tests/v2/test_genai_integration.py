"""Signed Google turns and model routing through the public sync and async APIs."""

import json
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
from tests.coverage._streams import async_items, resolve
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
    options: dict[str, Any] = dict(
        messages=[{"role": "user", "content": "pick"}], response_model=WireResult, max_retries=len(responses) - 1
    )
    if success:
        result = await resolve(client.create(**options), asynchronous)
        assert result.item_id == "ok"
    else:
        with pytest.raises(InstructorRetryException) as exc:
            await resolve(client.create(**options), asynchronous)
        assert exc.value.n_attempts == failures
    assert generate.call_count == len(responses)
    for n, call in enumerate(generate.call_args_list):
        turns = call.kwargs["contents"]
        assert len(turns) == 1 + 2 * n
        for i, (previous, correction) in enumerate(zip(turns[1::2], turns[2::2], strict=True)):
            assert previous == bad[i].candidates[0].content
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
    options: dict[str, Any] = dict(messages=[{"role": "user", "content": "Ping"}], response_model=None)
    assert await resolve(create(**options), asynchronous) is response
    template = types.Content(role="user", parts=[types.Part(text="{{ prompt }}")])
    options.update(messages=[template], context={"prompt": "Ping"})
    chunks = await resolve(create(model="override", stream=True, **options), asynchronous)
    assert ([x async for x in chunks] if asynchronous else list(chunks)) == [response]
    assert template.parts[0].text == "{{ prompt }}"
    for method, name in ((generate, "gemini-default"), (stream, "override")):
        method.assert_called_once()
        assert method.call_args.kwargs == {
            "model": name,
            "contents": [types.Content(role="user", parts=[types.Part(text="Ping")])],
        }
