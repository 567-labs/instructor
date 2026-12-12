from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from hypothesis import example, given, settings, strategies as st

from instructor import from_provider
from instructor.models import _EXAMPLES
from instructor.v2.core.client import AsyncInstructor, Instructor
from instructor.v2.core.errors import IncompleteOutputException
from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from instructor.v2.providers.writer.handlers import (
    WriterToolsHandler,
    handle_writer_tools,
    reask_writer_json,
    reask_writer_tools,
)
from tests._models import User, turn
from tests.coverage._openai import chat_chunk
from tests.coverage._streams import resolve
from tests.coverage.client_cleanup import close_async_provider_client, close_provider_client
from tests.v2._answers import sdk_response

MESSAGES = turn("Return Ada, age 37")
PROVIDERS = ("cerebras", "fireworks", "groq", "writer")


def response_payload(provider, model, name, age):
    reply = sdk_response(Provider(provider), [("User", {"name": name, "age": age})])
    payload = reply.model_dump(mode="json", exclude_none=True)
    payload.update(model=model, system_fingerprint="coverage-fingerprint", time_info={})
    if provider == "writer":
        payload["choices"][0]["message"]["content"] = ""
    return payload


@pytest.mark.parametrize("provider", PROVIDERS)
@settings(max_examples=6)
@given(name=st.text(max_size=35), age=st.integers(-1, 105))
@example(name="Ada", age=37)
async def test_native_chat_over_http(provider, asynchronous, name, age):
    """9b000ee3, efabcf5f. A native SDK client alone determines how its method must be awaited."""
    owner = Provider(provider)
    model = _EXAMPLES[provider].partition("/")[2]
    paths = {"groq": "/openai/v1/chat/completions", "writer": "/v1/chat"}
    seen = []

    def handle(request):
        assert request.url.host == f"{provider}.invalid"
        assert request.url.path == paths.get(provider, "/v1/chat/completions")
        body = json.loads(request.content)
        seen.append(body)
        if not body.get("stream"):
            return httpx.Response(200, json=response_payload(provider, body["model"], name, age))
        chunk = chat_chunk({"role": "assistant", "content": "streamed"}, finish_reason="stop")
        chunk.model = body["model"]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=f"data: {chunk.model_dump_json(exclude_none=True)}\n\ndata: [DONE]\n\n",
        )

    http = httpx.AsyncClient if asynchronous else httpx.Client
    transport = http(transport=httpx.MockTransport(handle), trust_env=False)
    client = from_provider(
        f"{provider}/{model}",
        api_key="test-key",
        async_client=asynchronous,
        mode=Mode.TOOLS,
        base_url=f"https://{provider}.invalid",
        http_client=transport,
        _strict_response_validation=provider != "fireworks",
    )
    native = client.client
    assert not seen
    try:
        assert type(client) is (AsyncInstructor if asynchronous else Instructor)
        assert client.provider is owner and client.mode is Mode.TOOLS
        parsed = await resolve(client.create(User, MESSAGES, max_retries=0), asynchronous)
        assert isinstance(parsed, User) and (parsed.name, parsed.age) == (name, age)
        (body,) = seen
        assert body["messages"] == MESSAGES and body["model"] == model
        tool = {"type": "function", "function": {"name": "User"}}
        assert body["tools"][0]["type"] == "function" and body["tools"][0]["function"]["name"] == "User"
        assert body["tool_choice"] == ("auto" if owner is Provider.WRITER else tool)
        if provider == "fireworks" and asynchronous:
            stream = await client.create(None, MESSAGES, max_retries=0, stream=True)
            assert [c.choices[0].delta.content async for c in stream] == ["streamed"]
            assert seen[1]["stream"] is True and seen[1]["model"] == model
    finally:
        if asynchronous:
            await close_async_provider_client(native)
        else:
            close_provider_client(native)


@given(st.text(max_size=40), st.text(min_size=1, max_size=40))
def test_writer_reask_preserves_the_rejected_answer_and_reason(content, detail):
    turn = SimpleNamespace(role="assistant", content=content, tool_calls=[])
    choices = SimpleNamespace(choices=[SimpleNamespace(message=turn)])
    for reply in (choices, SimpleNamespace(text=content), SimpleNamespace(content=content)):
        retry = reask_writer_tools if reply is choices else reask_writer_json
        turns = retry({"messages": MESSAGES}, reply, ValueError(detail))["messages"]
        assert turns[:2] == [*MESSAGES, {"role": "assistant", "content": content}]
        assert detail in turns[2]["content"]
        if reply is choices:
            assert "fill tool call arguments/name correctly" in turns[2]["content"]


def test_writer_tools_helper_and_length_error_keep_writer_contract() -> None:
    prepared_model, kwargs = handle_writer_tools(User, {"messages": list(MESSAGES)})
    incomplete = sdk_response(Provider.WRITER, [("User", {"name": "Ada", "age": 37})], limited=True)

    assert prepared_model is User
    assert kwargs["tool_choice"] == "auto"
    assert kwargs["tools"][0]["function"]["name"] == "User"
    assert set(kwargs["tools"][0]["function"]["parameters"]["required"]) == {"name", "age"}
    with pytest.raises(IncompleteOutputException) as exc:
        WriterToolsHandler().parse_response(incomplete, User)
    assert exc.value.last_completion is incomplete
