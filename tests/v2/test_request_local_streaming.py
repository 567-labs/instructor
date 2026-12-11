"""Request-local routing with real SDK payloads, without network calls."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Generator, Iterable
from contextlib import aclosing
from typing import Any
from weakref import WeakKeyDictionary

import pytest
from anthropic.types import InputJSONDelta, RawContentBlockDeltaEvent, TextBlock, TextDelta
from hypothesis import example, given, settings, strategies as st
from pydantic import BaseModel, ValidationError, ValidationInfo, field_validator

from instructor import Mode, Provider
from instructor.v2.core.registry import mode_registry
from instructor.v2.core.streaming import StreamingModelState
from instructor.v2.dsl.iterable import IterableModel
from instructor.v2.dsl.parallel import ParallelBase
from instructor.v2.dsl.partial import Partial
from instructor.v2.providers.anthropic.handlers import AnthropicHandlerBase
from instructor.v2.providers.mistral.handlers import MistralHandlerBase
from instructor.v2.providers.openai.handlers import (
    OpenAIHandlerBase,
    OpenAIJSONHandler,
    OpenAIJSONSchemaHandler,
    OpenAIToolsHandler,
)
from instructor.v2.providers.xai.handlers import XAIHandlerBase
from tests.coverage._anthropic import message, tool
from tests.coverage._openai import chat_chunk, chat_completion, response_deltas, tool_call, tool_chunks
from tests.coverage._streams import async_items
from tests.coverage._xai import xai_event


class Person(BaseModel):
    name: str

    @field_validator("name")
    @classmethod
    def check_context(cls, value: str, info: ValidationInfo) -> str:
        if info.context and info.context.get("full_name") and " " not in value:
            raise ValueError("Rejected by current request context")
        return value


CHAT = (Mode.TOOLS, Mode.MD_JSON, Mode.JSON_SCHEMA)
HANDLERS = [
    mode_registry.get_handler_class(provider, mode)
    for provider, modes in (
        (Provider.OPENAI, (*CHAT, Mode.JSON, Mode.RESPONSES_TOOLS)),
        (Provider.ANTHROPIC, (Mode.TOOLS, Mode.JSON, Mode.JSON_SCHEMA)),
        (Provider.XAI, CHAT),
        (Provider.MISTRAL, CHAT),
    )
    for mode in modes
]
assert None not in HANDLERS
cases = pytest.mark.parametrize("handler_type", HANDLERS)
partial_person = Partial[Person]


def payloads(handler: Any, name: str = "Ada") -> tuple[Any, Any]:
    text = Person(name=name).model_dump_json()
    if handler.mode is Mode.MD_JSON and isinstance(handler, OpenAIHandlerBase):
        text = f"```json\n{text}\n```"
    using_tool = handler.mode == Mode.TOOLS
    if handler.mode is Mode.RESPONSES_TOOLS:
        from openai.types.responses import Response, ResponseFunctionToolCall

        call = ResponseFunctionToolCall(
            type="function_call", call_id="call_local", name="PartialPerson", arguments=text
        )
        return Response.model_construct(output=[call]), response_deltas("call_local", text)[0]
    if isinstance(handler, AnthropicHandlerBase):
        content = tool("PartialPerson", {"name": name}) if using_tool else TextBlock(type="text", text=text)
        delta = (
            InputJSONDelta(type="input_json_delta", partial_json=text)
            if using_tool
            else TextDelta(type="text_delta", text=text)
        )
        return message(content), RawContentBlockDeltaEvent(type="content_block_delta", index=0, delta=delta)
    if isinstance(handler, XAIHandlerBase):
        native_tool = dict(id="call_local", function=dict(name="PartialPerson", arguments=text))
        part: dict[str, Any] = dict(tool_calls=[native_tool]) if using_tool else dict(content=text)
        return xai_event(**part), xai_event(chunk=True, wire=True, **part)
    if using_tool:
        completion = chat_completion(tool_calls=[tool_call("PartialPerson", text)], usage=True)
        chunk = tool_chunks(text, name="PartialPerson")[0]
    else:
        completion = chat_completion(content=text, usage=True)
        chunk = chat_chunk({"content": text})
    if isinstance(handler, MistralHandlerBase):
        from tests.coverage._mistral import models

        return (
            models.ChatCompletionResponse.model_validate(completion.model_dump(exclude_unset=True)),
            models.CompletionEvent.model_validate({"data": chunk.model_dump(exclude_unset=True)}),
        )
    return completion, chunk


@cases
def test_legacy_stream_marker_applies_once_and_only_to_streamable_models(handler_type):
    handler = handler_type()
    streamable = (IterableModel(Person), partial_person)
    for model in (None, Person, *streamable):
        handler.mark_streaming_model(model, False)
        assert not handler._consume_streaming_flag(model)
        handler._register_streaming_from_kwargs(model, {"stream": True})
    for model in (None, object(), ParallelBase(Person), Person, *streamable):
        assert handler._consume_streaming_flag(model) == (model in streamable)
        assert not handler._consume_streaming_flag(model)


@cases
@given(routes=st.lists(st.sampled_from([False, True, None]), max_size=8))
@example(routes=[False, True, True, None])
@settings(max_examples=20)
def test_explicit_and_legacy_stream_routing_on_shared_models(handler_type, routes):
    """c28bba91. Explicit stream flags win regardless of how concurrent requests finish."""
    handler = handler_type()
    model = partial_person
    completion, chunk = payloads(handler)
    handler.mark_streaming_model(model, True)
    handler.mark_streaming_model(model, True)
    for route in routes:
        if route is None:
            model, _ = handler.prepare_request(model, {"stream": True, "messages": []})
            assert list(handler.parse_response(iter([chunk]), model))[-1].name == "Ada"
        elif route:
            assert list(handler.parse_response(iter([chunk]), model, stream=True))[-1].name == "Ada"
        else:
            assert handler.parse_response(completion, model, stream=False).name == "Ada"
        assert not handler._consume_streaming_flag(model)


@cases
@pytest.mark.parametrize("cancel", [True, False], ids=["cancel", "early-close"])
async def test_interleaved_streams_are_independent_and_release_the_provider(handler_type, cancel):
    handler = handler_type()
    entered, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    completion, chunk = payloads(handler)

    async def blocked():
        try:
            entered.set()
            await release.wait()
            yield chunk
        finally:
            closed.set()

    handler.mark_streaming_model(partial_person, True)
    async with aclosing(handler.parse_response(blocked(), partial_person, stream=True)) as parsed:
        pending = asyncio.create_task(anext(parsed))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            handler.mark_streaming_model(partial_person, True)
            assert handler.parse_response(completion, partial_person, stream=False).name == "Ada"
            other = async_items([payloads(handler, "Grace")[1]])
            handler.mark_streaming_model(partial_person, True)
            items = handler.parse_response(other, partial_person, stream=True, is_async=True)
            assert [item.name async for item in items][-1] == "Grace"
            assert not pending.done()
        finally:
            if cancel:
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
                assert closed.is_set()
            else:
                release.set()
                assert (await asyncio.wait_for(pending, 2)).name == "Ada"
    assert closed.is_set()
    assert handler.parse_response(completion, partial_person, stream=False).name == "Ada"


def test_streaming_flag_is_consumed_once_under_interleaving():
    results = []

    class RacingMarkers(WeakKeyDictionary):
        def __contains__(self, key):
            # Simulate a competing pop between a membership test and deletion.
            found = super().__contains__(key)
            if found:
                results.append(self.pop(key) is None)
            return found

    state = StreamingModelState()
    state._streaming_models = RacingMarkers()
    state.mark_streaming_model(partial_person, True)
    results.append(state._consume_streaming_flag(partial_person))
    assert results.count(True) == 1
    assert not state._consume_streaming_flag(partial_person)
    assert not state._consume_streaming_flag(None)


@cases
async def test_async_validation_is_deferred_and_local_to_the_request(handler_type):
    handler = handler_type()
    _, chunk = payloads(handler)
    handler.mark_streaming_model(partial_person, True)
    with pytest.raises(ValidationError):
        list(handler.parse_response(iter([chunk]), partial_person, stream=True, validation_context={"full_name": True}))
    assert not handler._consume_streaming_flag(partial_person)
    parsed = handler.parse_response(
        async_items([chunk]), partial_person, stream=True, validation_context={"full_name": True}
    )
    with pytest.raises(ValidationError):
        await anext(parsed)
    assert list(handler.parse_response(iter([chunk]), partial_person, stream=True))[-1].name == "Ada"
    corrected = handler.parse_response(
        iter([payloads(handler, "Ada Lovelace")[1]]),
        partial_person,
        stream=True,
        validation_context={"full_name": True},
    )
    if isinstance(handler, OpenAIHandlerBase):
        assert isinstance(corrected, Generator)
    final = list(corrected)[-1]
    assert isinstance(final, Person) and final.name == "Ada Lovelace"


async def test_same_model_across_providers_and_modes() -> None:
    model = partial_person

    async def run(handler_type: Any, index: int):
        handler = handler_type()
        name = f"Person {index}"
        completion, chunk = payloads(handler, name)
        handler.mark_streaming_model(model, True)

        async def source():
            await asyncio.sleep(0)
            yield chunk

        parsed = handler.parse_response(source(), model, stream=True)
        assert [item async for item in parsed][-1].name == name
        assert handler.parse_response(completion, model, stream=False).name == name

    await asyncio.gather(*(run(handler, index) for index, handler in enumerate(HANDLERS)))


@cases
async def test_sdk_async_iterable_owns_its_resource(handler_type):
    handler = handler_type()

    class Page:
        closed = False

        async def __aiter__(self):
            yield payloads(handler)[1]

        async def aclose(self):
            self.closed = True

    page = Page()
    items = handler.parse_response(page, partial_person, stream=True)
    assert [item async for item in items][-1].name == "Ada"
    assert page.closed


async def test_custom_async_parser_can_require_mode_without_a_sync_parser():
    class Envelope(BaseModel):
        @classmethod
        async def from_streaming_response_async(cls, events, *, stream_extractor, mode):
            assert mode == Mode.JSON
            async for text in stream_extractor(events):
                yield Person.model_validate_json(text)

    handler = OpenAIJSONHandler()

    parsed = handler._parse_streaming_response(Envelope, async_items([payloads(handler)[1]]), None, None)
    assert [item.name async for item in parsed] == ["Ada"]


def test_openai_tools_streaming_iterable_not_parallel():
    handler = OpenAIToolsHandler()
    response_model, kwargs = handler.prepare_request(Iterable[Person], {"stream": True})

    assert kwargs["tool_choice"] != "auto"
    assert handler._consume_streaming_flag(response_model)


@given(st.text(max_size=25))
def test_sync_partial_yields_before_reading_next_chunk_and_closes(name: str) -> None:
    """6fcf8911. An open string yields immediately, even across escaped character boundaries."""
    closed = False

    def source():
        nonlocal closed
        try:
            yield chat_chunk({"content": '{"name":' + json.dumps(name)[:-1]})
            pytest.fail("The stream read the next chunk before the first yield")
        finally:
            closed = True

    result = OpenAIJSONSchemaHandler().parse_response(source(), partial_person, stream=True)
    assert next(result).name == name
    result.close()
    assert closed
