from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from hypothesis import example, given, settings, strategies as st

from instructor import AsyncInstructor, Instructor, Mode, Provider, from_provider
from instructor.models import _EXAMPLES
from instructor.v2.core.errors import IncompleteOutputException
from instructor.v2.providers.writer.handlers import (
    WriterToolsHandler,
    handle_writer_tools,
    reask_writer_json,
    reask_writer_tools,
)
from tests._models import User, turn
from tests.coverage._openai import chat_chunk
from tests.coverage._streams import collect_items, resolve
from tests.v2._answers import sdk_response

MESSAGES = turn("Return Ada, age 37")
TOOL = {"type": "function", "function": {"name": "User"}}


@pytest.mark.parametrize(
    "provider,path,content,choice",
    [
        ("cerebras", "/v1/chat/completions", None, TOOL),
        ("fireworks", "/v1/chat/completions", None, TOOL),
        ("groq", "/openai/v1/chat/completions", None, TOOL),
        ("writer", "/v1/chat", "", "auto"),
    ],
)
@settings(max_examples=6)
@given(name=st.text(max_size=35), age=st.integers(-1, 105))
@example(name="Ada", age=37)
async def test_native_chat_over_http(provider, path, content, choice, asynchronous, name, age):
    """9b000ee3, efabcf5f. A native SDK client alone determines how its method must be awaited."""
    owner = Provider(provider)
    model = _EXAMPLES[provider].partition("/")[2]
    reply = sdk_response(owner, [("User", dict(name=name, age=age))], text=content)
    payload = reply.model_dump(mode="json", exclude_none=True)
    payload.update(model=model, system_fingerprint="coverage-fingerprint", time_info={})
    seen = []

    def handle(request):
        assert (request.url.host, request.url.path) == (f"{provider}.invalid", path)
        body = json.loads(request.content)
        seen.append(body)
        if not body.get("stream"):
            return httpx.Response(200, json=payload)
        chunk = chat_chunk({"role": "assistant", "content": "streamed"}, finish_reason="stop")
        chunk.model = body["model"]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=f"data: {chunk.model_dump_json(exclude_none=True)}\n\ndata: [DONE]\n\n",
        )

    http, wrapper = (httpx.AsyncClient, AsyncInstructor) if asynchronous else (httpx.Client, Instructor)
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
    try:
        assert not seen
        assert (type(client), client.provider, client.mode) == (wrapper, owner, Mode.TOOLS)
        parsed = await resolve(client.create(User, MESSAGES, max_retries=0), asynchronous)
        assert isinstance(parsed, User)
        assert (parsed.name, parsed.age) == (name, age)
        (body,) = seen
        assert (body["messages"], body["model"]) == (MESSAGES, model)
        (spec,) = body["tools"]
        assert (spec["type"], spec["function"]["name"]) == ("function", "User")
        assert body["tool_choice"] == choice
        if provider == "fireworks":
            stream = await resolve(client.create(None, MESSAGES, max_retries=0, stream=True), asynchronous)
            [chunk] = await collect_items(stream, asynchronous)
            assert chunk.choices[0].delta.content == "streamed"
            assert seen[1]["stream"] is True
            assert seen[1]["model"] == model
    finally:
        await resolve(client.client.close(), asynchronous)


@given(st.text(max_size=40), st.text(min_size=1, max_size=40))
def test_writer_reask_preserves_the_rejected_answer_and_reason(content, detail):
    turn = SimpleNamespace(role="assistant", content=content, tool_calls=[])
    choices = SimpleNamespace(choices=[SimpleNamespace(message=turn)])
    for retry, reply, hint in (
        (reask_writer_tools, choices, "fill tool call arguments/name correctly"),
        (reask_writer_json, SimpleNamespace(text=content), "Correct your JSON"),
        (reask_writer_json, SimpleNamespace(content=content), "Correct your JSON"),
    ):
        turns = retry({"messages": MESSAGES}, reply, ValueError(detail))["messages"]
        assert turns[:2] == [*MESSAGES, {"role": "assistant", "content": content}]
        assert detail in turns[2]["content"]
        assert hint in turns[2]["content"]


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
