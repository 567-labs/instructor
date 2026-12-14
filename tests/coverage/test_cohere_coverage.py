"""Focused coverage for the v2 Cohere clients and mode handlers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import cohere
import httpx
import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel

from instructor import AsyncInstructor, Instructor, Mode, Partial, Provider
from instructor.v2.core.errors import ConfigurationError, ResponseParsingError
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
from tests.coverage._streams import collect_items, mock_call, parse_stream, resolve, stream_source


class Answer(BaseModel):
    answer: int


def _v1_response(text: str) -> cohere.NonStreamedChatResponse:
    return cohere.NonStreamedChatResponse(text=text, finish_reason="COMPLETE")


def _v2_response(text: str) -> cohere.ChatResponse:
    return cohere.ChatResponse(
        id="response-1",
        finish_reason="COMPLETE",
        message=cohere.AssistantMessageResponse(content=[cohere.TextAssistantMessageResponseContentItem(text=text)]),
    )


def _v2_delta(text: str | None) -> cohere.ContentDeltaStreamedChatResponseV2:
    return cohere.ContentDeltaStreamedChatResponseV2.model_validate({"delta": {"message": {"content": {"text": text}}}})


def _stream_events(answer: int) -> list[Any]:
    return [_v2_delta('{"tasks":['), cohere.ContentEndStreamedChatResponseV2(), _v2_delta(f'{{"answer":{answer}}}]}}')]


@pytest.mark.parametrize("version", ["v1", "v2"])
async def test_cohere_clients_retry_and_stream(version: str, asynchronous: bool, own_sdk) -> None:
    clients, response = {
        "v1": ((cohere.Client, cohere.AsyncClient), _v1_response),
        "v2": ((cohere.ClientV2, cohere.AsyncClientV2), _v2_response),
    }[version]
    http, wrapper = (httpx.AsyncClient, AsyncInstructor) if asynchronous else (httpx.Client, Instructor)
    transport = await own_sdk(http(trust_env=False))
    raw = clients[asynchronous](api_key="test-key", base_url="http://127.0.0.1:9", httpx_client=transport)
    chat = raw.chat = mock_call(asynchronous, side_effect=[response('{"answer":"wrong"}'), response('{"answer":7}')])
    raw.chat_stream = Mock(return_value=stream_source(_stream_events(8), asynchronous))
    wrapped = from_cohere(raw, mode=Mode.TOOLS)
    assert isinstance(wrapped, wrapper)
    assert (wrapped.provider, wrapped.mode) == (Provider.COHERE, Mode.TOOLS)
    assert wrapped.kwargs["_cohere_client_version"] == version
    answer = await resolve(
        wrapped.create(Answer, turn("Give the answer"), model_name="command-r", max_retries=1), asynchronous
    )
    assert isinstance(answer, Answer)
    assert answer.model_dump() == {"answer": 7}
    items = wrapped.create_iterable(turn("Stream the answer"), Answer, model_name="command-r", max_retries=0)
    assert await collect_items(items, asynchronous) == [Answer(answer=8)]
    assert (chat.call_count, raw.chat_stream.call_count) == (2, 1)
    retry_kwargs, stream_kwargs = chat.call_args.kwargs, raw.chat_stream.call_args.kwargs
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
    if isinstance(wrapped, AsyncInstructor):
        assert chat.await_count == 2
        raw.chat = Mock(return_value=response('{"answer":13}'))
        fallback = await wrapped.create(Answer, turn("Give the answer"), model_name="command-r", max_retries=0)
        assert fallback.model_dump() == {"answer": 13}
        raw.chat.assert_called_once()


def test_cohere_v1_conversion_and_invalid_response_shapes():
    messages = [*turn("First"), {"role": "assistant", "content": "Second"}, *turn("Third")]
    options = dict(_cohere_client_version="v1", messages=messages, model_name="command-r", strict=True)
    assert _convert_messages_to_cohere_v1(options) == {
        "message": "Third",
        "chat_history": [{"role": "user", "message": "First"}, {"role": "assistant", "message": "Second"}],
        "model": "command-r",
    }
    opaque = [SimpleNamespace(type="thinking", text="ignored"), SimpleNamespace(type="image")]
    for reply in (object(), SimpleNamespace(message=SimpleNamespace(content=opaque))):
        with pytest.raises(ResponseParsingError, match="Could not extract text"):
            _extract_text_from_response(reply)


def test_cohere_stream_chunk_shapes_and_sync_extractor() -> None:
    chunks = [
        cohere.ContentEndStreamedChatResponseV2(),
        cohere.TextGenerationStreamedChatResponse(text="v1 text"),
        _v2_delta(None),
        _v2_delta("v2 text"),
    ]
    assert list(map(_extract_text_from_stream_chunk, chunks)) == [None, "v1 text", None, "v2 text"]
    assert list(CohereToolsHandler().extract_streaming_json(chunks)) == ["v1 text", "v2 text"]


@pytest.mark.parametrize("caller_async", [False, True])
async def test_cohere_stream_protocol_follows_source(asynchronous, caller_async):
    handler = CohereToolsHandler()
    options = dict(validation_context={"request_id": "req-1"}, strict=True) if caller_async else {}
    result = await parse_stream(
        handler, IterableModel(Answer), _stream_events(11), asynchronous, stream=True, is_async=caller_async, **options
    )
    assert result == [Answer(answer=11)]
    with pytest.raises(ConfigurationError, match="Iterable or Partial"):
        handler.parse_response(iter(_stream_events(13)), Answer, stream=True)


def test_cohere_tools_falls_back_when_tool_call_has_no_parameters() -> None:
    response = SimpleNamespace(text='{"answer":14}', tool_calls=[SimpleNamespace(name="answer")])

    assert CohereToolsHandler().parse_response(response, Answer) == Answer(answer=14)


@pytest.mark.parametrize("handler", [CohereJSONSchemaHandler(), CohereMDJSONHandler()])
def test_cohere_json_handlers_reask_v1_and_reject_streaming(handler: Any) -> None:
    prior = {"role": "assistant", "message": "Earlier"}
    user = {"role": "user", "message": "Original question"}
    invalid = ValueError("invalid field")
    bare = handler.handle_reask({"message": user["message"]}, object(), invalid)
    legacy = {"message": user["message"], "chat_history": [prior]}
    retry = handler.handle_reask(legacy, _v1_response('{"answer":"wrong"}'), invalid)
    assert bare["chat_history"] == [user]
    assert "invalid field" in bare["message"]
    assert "object object" in bare["message"]
    assert retry["chat_history"] == [prior, user]
    assert 'JSON:\n{"answer":"wrong"}' in retry["message"]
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
    records = await parse_stream(CohereToolsHandler(), Partial[Quoted], iter(events), asynchronous, stream=True)
    assert records[-1] == expected
    if width == 1:
        assert len(records) > 1


def test_fenced_record_emits_before_the_next_sdk_event():
    chunks = iter([_v2_delta('```json\n{"answer":42'), _v2_delta("}\n```")])
    fragments = CohereToolsHandler().extract_streaming_json(chunks)
    assert next(fragments) == '{"answer":42'
    assert list(fragments) == ["}"]
