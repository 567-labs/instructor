from __future__ import annotations

import importlib
import inspect
import json
from types import SimpleNamespace

import httpx
import pytest
from hypothesis import example, given, settings, strategies as st
from openai.types.chat import ChatCompletion

from instructor.v2.core.client import AsyncInstructor, Instructor
from instructor.v2.core.errors import ClientError, IncompleteOutputException, ModeError, ResponseParsingError
from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from instructor.v2.dsl.iterable import IterableModel
from instructor.v2.providers.writer.handlers import (
    WriterJSONSchemaHandler,
    WriterMDJSONHandler,
    WriterToolsHandler,
    handle_writer_tools,
    reask_writer_json,
    reask_writer_tools,
)
from tests._models import User, turn
from tests.coverage._openai import chat_chunk, chat_completion, tool_call, tool_chunks
from tests.coverage._streams import parse_stream, resolve
from tests.coverage.client_cleanup import (
    clear_proxy_environment,
    close_async_provider_client,
    close_provider_client,
    ignore_fireworks_pydantic_warning,
)

MESSAGES = turn("Return Ada, age 37")
PROVIDERS = ("cerebras", "fireworks", "groq", "writer")


def tool_response(name="Ada", age=37) -> ChatCompletion:
    invocation = tool_call("User", {"name": name, "age": age}, "call-user")
    return chat_completion(tool_calls=[invocation], finish_reason="tool_calls", usage=True)


def response_payload(provider, model, name, age):
    payload = tool_response(name, age).model_dump(mode="json", exclude_none=True)
    payload.update(model=model, system_fingerprint="coverage-fingerprint", time_info={})
    if provider == "writer":
        payload["choices"][0]["message"]["content"] = ""
    return payload


async def sdk_client(provider, module, transport, asynchronous):
    namespace = module.groq if provider == "groq" else module
    cls = getattr(namespace, ("Async" if asynchronous else "") + provider.capitalize())
    options = {"api_key": "test-key", "base_url": f"https://{provider}.invalid"}
    if provider == "fireworks" and "http_client" not in inspect.signature(cls).parameters:
        # Fireworks 0.x hard-wires its transport and requires the /v1 suffix.
        client = cls(**dict(options, base_url=options["base_url"] + "/v1"))
        if asynchronous:
            await client._client_v1._async_client.aclose()
            client._client_v1._async_client = transport
        else:
            client._client_v1._client.close()
            client._client_v1._client = transport
        return client
    extra = {"warm_tcp_connection": False} if provider == "cerebras" else {}
    if provider != "fireworks":
        extra["_strict_response_validation"] = True
    return cls(**options, **extra, http_client=transport)


@pytest.mark.parametrize("provider", PROVIDERS)
@settings(max_examples=6)
@given(name=st.text(max_size=35), age=st.integers(-1, 105))
@example(name="Ada", age=37)
async def test_native_chat_over_http(provider, asynchronous, name, age):
    """9b000ee3, efabcf5f. A native SDK client alone determines how its method must be awaited."""
    with ignore_fireworks_pydantic_warning():
        module = importlib.import_module(f"instructor.v2.providers.{provider}.client")
    factory = getattr(module, f"from_{provider}")
    owner = Provider(provider)
    model = "async-model" if asynchronous else "sync-model"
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
    with pytest.MonkeyPatch.context() as patch:
        clear_proxy_environment(patch)
        transport = http(transport=httpx.MockTransport(handle), trust_env=False)
        native = await sdk_client(provider, module, transport, asynchronous)
    try:
        with pytest.raises(ClientError, match="Client must be an instance.*Got: object"):
            factory(object())
        with pytest.raises(ModeError) as exc:
            factory(native, mode=Mode.RESPONSES_TOOLS)
        assert exc.value.provider == owner.value
        assert exc.value.mode == Mode.RESPONSES_TOOLS.value
        assert Mode.TOOLS.value in exc.value.valid_modes

        client = factory(native, mode=Mode.TOOLS, model=model)
        assert type(client) is (AsyncInstructor if asynchronous else Instructor)
        assert client.client is native and client.provider is owner and client.mode is Mode.TOOLS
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
    incomplete = tool_response()
    incomplete.choices[0].finish_reason = "length"

    assert prepared_model is User
    assert kwargs["tool_choice"] == "auto"
    assert kwargs["tools"][0]["function"]["name"] == "User"
    assert set(kwargs["tools"][0]["function"]["parameters"]["required"]) == {"name", "age"}
    with pytest.raises(IncompleteOutputException) as exc:
        WriterToolsHandler().parse_response(incomplete, User)
    assert exc.value.last_completion is incomplete


@pytest.mark.parametrize("response", [object(), SimpleNamespace(choices=[]), chat_completion()])
def test_writer_tools_rejects_malformed_responses(response):
    message = "No tool calls" if getattr(response, "choices", None) else "No choices"
    with pytest.raises(ResponseParsingError, match=message) as error:
        WriterToolsHandler().parse_response(response, User)

    assert error.value.mode == Mode.TOOLS.value
    assert error.value.raw_response is response


@pytest.mark.parametrize("empty", [True, False])
def test_writer_md_json_with_blocks_or_empty_turns(empty):
    system = {"role": "system", "content": [{"type": "text", "text": "Be concise"}]}
    model, request = WriterMDJSONHandler().prepare_request(User, {"messages": [] if empty else [system, *MESSAGES]})
    assert model and issubclass(model, User)
    first, last = request["messages"]
    assert (first["role"], last["role"]) == ("system", "user")
    prompt = first["content"] if empty else first["content"][0]["text"]
    assert '"age"' in prompt and '"name"' in prompt
    if not empty:
        assert prompt.startswith("Be concise\n\n")
    assert "```json codeblock" in (last["content"] if empty else last["content"][-1]["text"])


WRITER = (WriterToolsHandler, WriterMDJSONHandler, WriterJSONSchemaHandler)


@pytest.mark.parametrize("handler_type", WRITER)
def test_writer_handler_modes_prepare_parse_and_reask(handler_type):
    text = '{"name":"Ada","age":37}'
    if handler_type is WriterMDJSONHandler:
        text = f"```json\n{text}\n```"
    response = tool_response() if handler_type is WriterToolsHandler else chat_completion(content=text, usage=True)
    handler = handler_type()
    empty_request = {"messages": list(MESSAGES)}

    assert handler.prepare_request(None, empty_request) == (None, empty_request)
    model, kwargs = handler.prepare_request(
        User, {"messages": [{"role": "system", "content": "Keep the reply short"}, *MESSAGES]}
    )
    assert model is not None
    parsed = handler.parse_response(response, model, strict=True)
    reasked = handler.handle_reask({"messages": list(MESSAGES)}, response, ValueError("age must be present"))

    assert issubclass(model, User)
    assert isinstance(parsed, User)
    assert parsed.model_dump() == {"name": "Ada", "age": 37}
    assert reasked["messages"][1]["role"] == "assistant"
    assert "age must be present" in reasked["messages"][2]["content"]
    if isinstance(handler, WriterToolsHandler):
        assert kwargs["tool_choice"] == "auto"
        assert kwargs["tools"][0]["function"]["name"] == "User"
    elif isinstance(handler, WriterMDJSONHandler):
        assert kwargs["messages"][0]["content"].startswith("Keep the reply short\n\n")
        assert '"age"' in kwargs["messages"][0]["content"]
    else:
        assert kwargs["response_format"]["type"] == "json_schema"
        assert set(kwargs["response_format"]["json_schema"]["schema"]["required"]) == {"name", "age"}


@pytest.mark.parametrize("cls", WRITER)
async def test_writer_streaming_preserves_frame_boundaries(cls, asynchronous):
    handler = cls()
    model, kwargs = handler.prepare_request(IterableModel(User), {"messages": list(MESSAGES), "stream": True})
    text = '{"tasks":[{"name":"Ada","age":37}]}'
    if cls is WriterMDJSONHandler:
        text = f"```json\n{text}\n```"
    pieces = [text[:15], text[15:]]
    events = tool_chunks(*pieces) if cls is WriterToolsHandler else [chat_chunk({"content": part}) for part in pieces]
    assert kwargs["stream"] is True
    assert await parse_stream(handler, model, events, asynchronous) == [User(name="Ada", age=37)]
    assert handler._consume_streaming_flag(model) is False
