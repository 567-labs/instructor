"""Request-local routing with real SDK payloads, without network calls."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Generator
from contextlib import aclosing
from typing import Any
from weakref import WeakKeyDictionary

import pytest
from hypothesis import example, given, settings, strategies as st
from pydantic import BaseModel, ValidationError, ValidationInfo, field_validator

from instructor import Mode, Provider
from instructor.v2.core.registry import mode_registry
from instructor.v2.core.streaming import StreamingModelState
from instructor.v2.dsl.iterable import IterableModel
from instructor.v2.dsl.parallel import ParallelBase
from instructor.v2.dsl.partial import Partial
from instructor.v2.providers.openai.handlers import OpenAIHandlerBase, OpenAIJSONHandler, OpenAIJSONSchemaHandler
from tests.coverage._openai import chat_chunk, function_response
from tests.coverage._streams import async_items, chat_events, collect_items
from tests.coverage._xai import xai_event
from tests.v2._answers import sdk_response


class Person(BaseModel):
    name: str

    @field_validator("name")
    @classmethod
    def check_context(cls, value: str, info: ValidationInfo) -> str:
        if info.context and info.context.get("full_name") and " " not in value:
            raise ValueError("Rejected by current request context")
        return value


CHAT = (Mode.TOOLS, Mode.MD_JSON, Mode.JSON_SCHEMA)
HANDLERS = {
    mode_registry.get_handler_class(provider, mode): provider
    for provider, modes in (
        (Provider.OPENAI, (*CHAT, Mode.JSON, Mode.RESPONSES_TOOLS)),
        (Provider.ANTHROPIC, (Mode.TOOLS, Mode.JSON, Mode.JSON_SCHEMA)),
        (Provider.XAI, CHAT),
        (Provider.MISTRAL, CHAT),
    )
    for mode in modes
}
assert None not in HANDLERS
cases = pytest.mark.parametrize("handler_type", list(HANDLERS))
partial_person = Partial[Person]


def payloads(handler: Any, name: str = "Ada") -> tuple[Any, Any]:
    text = Person(name=name).model_dump_json()
    if handler.mode is Mode.MD_JSON and isinstance(handler, OpenAIHandlerBase):
        text = f"```json\n{text}\n```"
    provider = HANDLERS[type(handler)]
    calls = [("PartialPerson", {"name": name})] if handler.mode is Mode.TOOLS else []
    if handler.mode is Mode.RESPONSES_TOOLS:
        reply = function_response("local", "PartialPerson", text)
    else:
        reply = sdk_response(provider, calls, text=None if calls else text)
    if provider is Provider.XAI:
        tool = dict(id="call_local", function=dict(name="PartialPerson", arguments=text))
        part: dict[str, Any] = dict(tool_calls=[tool]) if calls else dict(content=text)
        chunk = xai_event(chunk=True, wire=True, **part)
    else:
        (chunk,) = chat_events(provider, handler.mode, "PartialPerson", [text])
    return reply, chunk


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

    class Page:
        closed = False

        async def __aiter__(self):
            yield payloads(handler, "Grace")[1]

        async def aclose(self):
            self.closed = True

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
            other = Page()
            handler.mark_streaming_model(partial_person, True)
            items = handler.parse_response(other, partial_person, stream=True, is_async=True)
            assert [item.name async for item in items][-1] == "Grace"
            assert other.closed and not pending.done()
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
async def test_validation_timing_and_context_are_local_to_the_request(handler_type, asynchronous):
    handler = handler_type()

    def parse(name, strict):
        _, chunk = payloads(handler, name)
        events = async_items([chunk]) if asynchronous else iter([chunk])
        context = {"full_name": True} if strict else None
        return handler.parse_response(events, partial_person, stream=True, validation_context=context)

    handler.mark_streaming_model(partial_person, True)
    if asynchronous:
        deferred = parse("Ada", True)
        with pytest.raises(ValidationError, match="current request context"):
            await anext(deferred)
    else:
        with pytest.raises(ValidationError, match="current request context"):
            list(parse("Ada", True))
    assert not handler._consume_streaming_flag(partial_person)
    for name, strict in [("Ada", False), ("Ada Lovelace", True)]:
        result = parse(name, strict)
        if isinstance(handler, OpenAIHandlerBase) and not asynchronous:
            assert isinstance(result, Generator)
        assert (await collect_items(result, asynchronous))[-1] == Person(name=name)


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
