"""Focused coverage for the v2 Cohere clients and mode handlers."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import cohere
import httpx
import pytest
import pytest_asyncio
from hypothesis import given, strategies as st
from pydantic import BaseModel

from instructor import Partial
from instructor.v2.core.client import AsyncInstructor, Instructor
from instructor.v2.core.errors import ClientError, ConfigurationError, ModeError, ResponseParsingError
from instructor.v2.core.mode import Mode, reset_deprecated_mode_warnings
from instructor.v2.core.providers import Provider
from instructor.v2.dsl.iterable import IterableModel
from instructor.v2.providers.cohere.client import from_cohere
from instructor.v2.providers.cohere.handlers import (
    CohereJSONSchemaHandler,
    CohereMDJSONHandler,
    CohereToolsHandler,
    _convert_messages_to_cohere_v1,
    _extract_text_from_response,
    _extract_text_from_stream_chunk,
)
from tests._models import turn
from tests.coverage._streams import async_items, collect_items, resolve


class Answer(BaseModel):
    answer: int


@pytest.fixture
def http_client() -> Iterator[httpx.Client]:
    with httpx.Client(trust_env=False) as client:
        yield client


@pytest_asyncio.fixture
async def async_http_client() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(trust_env=False) as client:
        yield client


def _v1_response(text: str) -> cohere.NonStreamedChatResponse:
    return cohere.NonStreamedChatResponse(text=text, finish_reason="COMPLETE")


def _v2_response(text: str) -> cohere.ChatResponse:
    return cohere.ChatResponse(
        id="response-1",
        finish_reason="COMPLETE",
        message=cohere.AssistantMessageResponse(content=[cohere.TextAssistantMessageResponseContentItem(text=text)]),
    )


def _v2_delta(text: str | None) -> cohere.ContentDeltaV2ChatStreamResponse:
    return cohere.ContentDeltaV2ChatStreamResponse(
        delta=cohere.ChatContentDeltaEventDelta(
            message=cohere.ChatContentDeltaEventDeltaMessage(
                content=cohere.ChatContentDeltaEventDeltaMessageContent(text=text)
            )
        )
    )


def _stream_events(answer: int) -> list[Any]:
    return [_v2_delta('{"tasks":['), cohere.ContentEndV2ChatStreamResponse(), _v2_delta(f'{{"answer":{answer}}}]}}')]


@pytest.mark.parametrize("version", ["v1", "v2"])
async def test_cohere_clients_retry_and_stream(
    version: str, asynchronous: bool, http_client: httpx.Client, async_http_client: httpx.AsyncClient
) -> None:
    clients = (cohere.Client, cohere.AsyncClient) if version == "v1" else (cohere.ClientV2, cohere.AsyncClientV2)
    response = _v1_response if version == "v1" else _v2_response
    client_type: type[Any] = clients[asynchronous]
    raw = client_type(
        api_key="test-key",
        base_url="http://127.0.0.1:9",
        httpx_client=async_http_client if asynchronous else http_client,
    )
    chat = (AsyncMock if asynchronous else Mock)(side_effect=[response('{"answer":"wrong"}'), response('{"answer":7}')])
    raw.chat = chat
    events = _stream_events(8)
    raw.chat_stream = Mock(return_value=async_items(events) if asynchronous else iter(events))
    wrapped = from_cohere(raw, mode=Mode.TOOLS)
    assert isinstance(wrapped, AsyncInstructor if asynchronous else Instructor)
    assert (wrapped.provider, wrapped.mode, wrapped.kwargs["_cohere_client_version"]) == (
        Provider.COHERE,
        Mode.TOOLS,
        version,
    )
    messages = turn("Give the answer")
    result = wrapped.create(response_model=Answer, messages=messages, model_name="command-r", max_retries=1)
    answer = await resolve(result, asynchronous)
    assert isinstance(answer, Answer) and answer.model_dump() == {"answer": 7}
    messages = turn("Stream the answer")
    items = wrapped.create_iterable(response_model=Answer, messages=messages, model_name="command-r", max_retries=0)
    assert await collect_items(items, asynchronous) == [Answer(answer=8)]
    assert (chat.await_count if asynchronous else chat.call_count) == 2
    assert raw.chat_stream.call_count == 1
    retry_kwargs = raw.chat.call_args_list[1].kwargs
    stream_kwargs = raw.chat_stream.call_args.kwargs
    assert retry_kwargs["model"] == stream_kwargs["model"] == "command-r"
    assert "model_name" not in retry_kwargs
    assert "stream" not in stream_kwargs
    if version == "v1":
        assert "messages" not in retry_kwargs
        assert "Correct the following JSON response" in retry_kwargs["message"]
        assert retry_kwargs["chat_history"][-1]["message"] == "Give the answer"
        assert stream_kwargs["message"] == "Stream the answer"
    else:
        assert "Correct the following JSON response" in retry_kwargs["messages"][-1]["content"]
        assert stream_kwargs["messages"][-1]["content"] == "Stream the answer"


def test_cohere_legacy_tools_mode_warns_and_normalizes(http_client: httpx.Client) -> None:
    raw = cohere.ClientV2(api_key="test-key", base_url="http://127.0.0.1:9", httpx_client=http_client)
    reset_deprecated_mode_warnings()

    with pytest.warns(DeprecationWarning, match=r"Mode\.COHERE_TOOLS.*Mode\.TOOLS"):
        wrapped = from_cohere(raw, mode=Mode.COHERE_TOOLS)

    assert wrapped.mode is Mode.TOOLS
    reset_deprecated_mode_warnings()


async def test_async_cohere_client_accepts_a_non_awaitable_chat_fallback(
    monkeypatch: pytest.MonkeyPatch, async_http_client: httpx.AsyncClient
) -> None:
    raw = cohere.AsyncClientV2(api_key="test-key", base_url="http://127.0.0.1:9", httpx_client=async_http_client)
    chat = Mock(return_value=_v2_response('{"answer":13}'))
    monkeypatch.setattr(raw, "chat", chat)

    wrapped = from_cohere(raw, mode=Mode.TOOLS)
    result = await wrapped.create(
        response_model=Answer, messages=turn("Give the answer"), model_name="command-r", max_retries=0
    )

    assert result.model_dump() == {"answer": 13}
    chat.assert_called_once()


def test_cohere_factory_rejects_bad_mode_and_client(http_client: httpx.Client) -> None:
    raw = cohere.ClientV2(api_key="test-key", base_url="http://127.0.0.1:9", httpx_client=http_client)

    with pytest.raises(ModeError, match="Invalid mode 'json_mode'") as mode_error:
        from_cohere(raw, mode=Mode.JSON)

    assert mode_error.value.provider == "cohere"
    assert "tool_call" in mode_error.value.valid_modes
    with pytest.raises(ClientError, match="Got: object"):
        from_cohere(cast(cohere.ClientV2, object()), mode=Mode.TOOLS)


def test_cohere_v1_conversion_and_invalid_response_shapes() -> None:
    converted = _convert_messages_to_cohere_v1(
        {
            "_cohere_client_version": "v1",
            "messages": [
                {"role": "user", "content": "First"},
                {"role": "assistant", "content": "Second"},
                {"role": "user", "content": "Third"},
            ],
            "model_name": "command-r",
            "strict": True,
        }
    )

    assert converted == {
        "message": "Third",
        "chat_history": [{"role": "user", "message": "First"}, {"role": "assistant", "message": "Second"}],
        "model": "command-r",
    }
    with pytest.raises(ResponseParsingError, match="Could not extract text"):
        _extract_text_from_response(object())
    with pytest.raises(ResponseParsingError, match="Could not extract text"):
        _extract_text_from_response(
            SimpleNamespace(
                message=SimpleNamespace(
                    content=[SimpleNamespace(type="thinking", text="ignored"), SimpleNamespace(type="image")]
                )
            )
        )


def test_cohere_stream_chunk_shapes_and_sync_extractor() -> None:
    v1_text = cohere.TextGenerationStreamedChatResponse(text="v1 text")
    v2_text = _v2_delta("v2 text")
    empty_delta = _v2_delta(None)
    content_end = cohere.ContentEndV2ChatStreamResponse()

    assert _extract_text_from_stream_chunk(v1_text) == "v1 text"
    assert _extract_text_from_stream_chunk(v2_text) == "v2 text"
    assert _extract_text_from_stream_chunk(empty_delta) is None
    assert _extract_text_from_stream_chunk(content_end) is None
    assert list(CohereToolsHandler().extract_streaming_json([content_end, v1_text, empty_delta, v2_text])) == [
        "v1 text",
        "v2 text",
    ]


@pytest.mark.parametrize("caller_async", [False, True])
async def test_cohere_stream_protocol_follows_source(asynchronous, caller_async):
    handler = CohereToolsHandler()
    chunks = _stream_events(11)
    events = async_items(chunks) if asynchronous else chunks
    context, strict = ({"request_id": "req-1"}, True) if caller_async else (None, None)
    result = handler.parse_response(events, IterableModel(Answer), context, strict, stream=True, is_async=caller_async)
    assert await collect_items(result, asynchronous) == [Answer(answer=11)]
    with pytest.raises(ConfigurationError, match="Iterable or Partial"):
        handler.parse_response(iter(_stream_events(13)), Answer, stream=True)


def test_cohere_tools_falls_back_when_tool_call_has_no_parameters() -> None:
    response = SimpleNamespace(text='{"answer":14}', tool_calls=[SimpleNamespace(name="answer")])

    assert CohereToolsHandler().parse_response(response, Answer) == Answer(answer=14)


@pytest.mark.parametrize("handler", [CohereJSONSchemaHandler(), CohereMDJSONHandler()])
def test_cohere_json_handlers_reask_v1_and_reject_streaming(handler: Any) -> None:
    without_history = handler.handle_reask({"message": "Original question"}, object(), ValueError("invalid field"))
    with_history = handler.handle_reask(
        {"message": "Original question", "chat_history": [{"role": "assistant", "message": "Earlier"}]},
        _v1_response('{"answer":"wrong"}'),
        ValueError("invalid field"),
    )

    assert without_history["chat_history"] == [{"role": "user", "message": "Original question"}]
    assert "invalid field" in without_history["message"]
    assert "object object" in without_history["message"]
    assert with_history["chat_history"][-1] == {"role": "user", "message": "Original question"}
    assert 'JSON:\n{"answer":"wrong"}' in with_history["message"]
    with pytest.raises(ConfigurationError, match="Streaming is not supported"):
        handler.parse_response(iter(_stream_events(15)), Answer, stream=True)


class Quoted(BaseModel):
    value: list[dict[str, str]]


@given(value=st.text(alphabet='aé文"\\`{},[]', max_size=32), width=st.integers(1, 24))
async def test_partial_json_fences_remain_streamable(value, width, asynchronous):
    """Cohere can split a Markdown fence across events or place backticks inside a field."""
    expected = Quoted(value=[{"key": value}])
    text = "  ```json\n" + expected.model_dump_json() + "\n```"
    events = [_v2_delta(text[i : i + width]) for i in range(0, len(text), width)]
    source = async_items(events) if asynchronous else iter(events)
    stream = CohereToolsHandler().parse_response(source, Partial[Quoted], stream=True)
    records = await collect_items(stream, asynchronous)
    assert records[-1] == expected
    if width == 1:
        assert len(records) > 1


def test_fenced_record_emits_before_the_next_sdk_event():
    chunks = iter([_v2_delta('```json\n{"answer":42'), _v2_delta("}\n```")])
    fragments = CohereToolsHandler().extract_streaming_json(chunks)
    assert next(fragments) == '{"answer":42'
    assert list(fragments) == ["}"]
