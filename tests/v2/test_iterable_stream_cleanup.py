"""Iterable and Partial streaming release real SDK responses on early exit and errors."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncGenerator, Iterator
from contextlib import suppress
from itertools import product
from typing import Any

import pytest
from hypothesis import given, settings, strategies as st
from pydantic import BaseModel, Field, ValidationError

import instructor
from instructor import Mode
from tests import openai_http as httpx
from tests._http_server import QuietHandler, serve
from tests._models import turn
from tests.coverage._openai import chat_chunk
from tests.coverage._streams import async_items, chat_events, close_items, collect_items, next_item, stream_source


class Item(BaseModel):
    value: int = Field(ge=0)


MODES = [Mode.TOOLS, Mode.JSON, Mode.JSON_SCHEMA, Mode.MD_JSON, Mode.RESPONSES_TOOLS]
DONE = b"data: [DONE]\n\n"
PARTIAL, ITERABLE = instructor.Partial[Item], instructor.IterableModel(Item)


def stream_body(mode: Mode, invalid: bool) -> bytes:
    first = -1 if invalid else 1
    fragments = [f'{{"tasks":[{{"value":{first}}}', ',{"value":2}]}']
    if mode == Mode.MD_JSON:
        fragments = ["```json\n" + fragments[0], fragments[1] + "\n```"]
    events = chat_events(instructor.Provider.OPENAI, mode, "IterableItem", fragments)
    return b"".join(map(event_bytes, events))


def event_bytes(event: BaseModel) -> bytes:
    return f"data: {event.model_dump_json(exclude_unset=True)}\n\n".encode()


@pytest.fixture
def stream_endpoint(mode: Mode, outcome: str) -> Iterator[tuple[str, list[tuple[str, bool]]]]:
    calls: list[tuple[str, bool]] = []
    body = stream_body(mode, outcome == "validation-error")
    release = threading.Event()

    class Handler(QuietHandler):
        def do_POST(self) -> None:
            calls.append((self.path, self.read_json()["stream"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body) + len(DONE)))
            self.end_headers()
            if outcome != "cancel":
                self.wfile.write(body + DONE)
                return
            self.wfile.write(body)
            self.wfile.flush()
            release.wait()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(DONE)

    with serve(Handler) as url:
        try:
            yield url + "/v1", calls
        finally:
            release.set()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "asynchronous,outcome",
    [*product([True, False], ("close", "unread", "validation-error", "exhausted", "reuse")), (True, "cancel")],
)
async def test_iterable_releases_the_only_connection(stream_endpoint, mode, outcome, asynchronous, own_sdk):
    url, calls = stream_endpoint
    transport = httpx.AsyncClient if asynchronous else httpx.Client
    client = instructor.from_provider(
        "openai/local-contract",
        mode=mode,
        base_url=url,
        api_key="local",
        async_client=asynchronous,
        http_client=transport(
            limits=httpx.Limits(max_connections=1), timeout=httpx.Timeout(5, pool=0.1), trust_env=False
        ),
        max_retries=0,
    )
    await own_sdk(client.client)
    raw: list[Any] = []
    client.on("completion:response", raw.append)
    path = "/v1/responses" if mode == Mode.RESPONSES_TOOLS else "/v1/chat/completions"
    # Async helpers defer the first request until iteration.
    requests = {"unread": (int(not asynchronous),), "reuse": (1, 2)}
    for count in requests.get(outcome, (1,)):
        items = client.create_iterable(messages=turn("extract"), response_model=Item, max_retries=0)
        await consume(items, outcome, asynchronous, raw)
        assert calls == [(path, True)] * count
        assert [reply.response.is_closed for reply in raw] == [True] * count


async def consume(items, outcome, asynchronous, raw):
    expected = [Item(value=1), Item(value=2)]
    if outcome == "validation-error":
        with pytest.raises(ValidationError):
            await collect_items(items, asynchronous)
    elif outcome == "exhausted":
        assert await collect_items(items, asynchronous) == expected
    elif outcome == "cancel":
        assert [await anext(items), await anext(items)] == expected
        pending = asyncio.create_task(anext(items))
        await asyncio.sleep(0)  # Enter the blocked read before cancelling it.
        assert not pending.done()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    else:
        if outcome != "unread":
            assert await next_item(items, asynchronous) == expected[0]
            assert not raw[-1].response.is_closed
        await close_items(items, asynchronous)


@pytest.mark.parametrize("early", [False, True])
def test_close_handle_acquired_on_first_read(early):
    closed = []

    class Source:
        def __iter__(self):
            self.close = lambda: closed.append(True)
            yield '{"value":1}'

    items = ITERABLE.from_streaming_response(Source(), Source.__iter__)
    assert next(items) == Item(value=1)
    assert not closed
    if not early:
        assert list(items) == []
    items.close()
    assert closed == [True]


@pytest.mark.parametrize("source_kind", ["async-generator", "sync-close", "no-close"])
@pytest.mark.parametrize(
    "dsl,chunks", [(PARTIAL, ['{"value":1', "}"]), (ITERABLE, ['{"tasks":[{"value":1}', ',{"value":2}]}'])]
)
async def test_async_dsl_stream_closes_source_on_early_exit(dsl, chunks: list[str], source_kind: str) -> None:
    finalized: list[str] = []

    class Source:
        def __aiter__(self) -> AsyncGenerator[str, None]:
            return async_items(chunks)

    class SyncClose(Source):
        def close(self) -> None:
            finalized.append("sync-close")

    async def generator() -> AsyncGenerator[str, None]:
        try:
            for chunk in chunks:
                yield chunk
        finally:
            finalized.append("async-generator")

    source = {"async-generator": generator, "sync-close": SyncClose, "no-close": Source}[source_kind]()
    items = dsl.from_streaming_response_async(source, stream_extractor=aiter)
    assert (await anext(items)).value == 1
    assert not finalized
    await items.aclose()
    assert finalized == ([] if source_kind == "no-close" else [source_kind])


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("unread", [False, True])
async def test_async_partial_releases_even_an_unread_sdk_response(direct, unread):
    consumed: list[str] = []
    raw: list[Any] = []

    async def body():
        for part in ['{"value": 1', "}"]:
            consumed.append(part)
            yield event_bytes(chat_chunk({"content": part}))
        yield DONE

    def reply(_request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body())

    async with httpx.connected("http://local.invalid/v1", True, reply) as sdk:
        client = instructor.from_openai(sdk, mode=Mode.JSON, model="local")
        assert isinstance(client, instructor.AsyncInstructor)
        client.on("completion:response", raw.append)
        turns = turn("extract")
        if direct:
            items = await client.create(response_model=PARTIAL, messages=turns, stream=True)
            assert not raw[0].response.is_closed
        else:
            items = client.create_partial(Item, turns)
            assert not raw
        assert not consumed
        assert isinstance(items, AsyncGenerator)
        if not unread:
            assert (await anext(items)).value == 1
            assert not raw[0].response.is_closed
        await items.aclose()
        assert len(consumed) == int(not unread)
        assert len(raw) == int(direct or not unread)
        assert all(stream.response.is_closed for stream in raw)


@pytest.mark.parametrize("dsl", [ITERABLE, PARTIAL])
@given(items=st.lists(st.text(max_size=16), min_size=1, max_size=6))
@settings(max_examples=20)
async def test_closing_a_stream_releases_custom_decoders_in_reverse_order(dsl, asynchronous, items):
    released = []
    retained = []  # Cleanup must not depend on reference counting or the event loop's GC hooks.

    def sync(label, source):
        try:
            yield from map(str, source)
        finally:
            released.append(label)

    async def async_(label, source):
        try:
            async for item in source:
                yield str(item)
        finally:
            released.append(label)

    def wrap(label, source):
        result = (async_ if asynchronous else sync)(label, source)
        retained.append(result)
        return result

    native = stream_source([*items, "unread"], asynchronous)
    read = dsl.from_streaming_response_async if asynchronous else dsl.from_streaming_response
    result = read(wrap("provider", native), lambda s: wrap("extract", s), lambda s: wrap("parse", s))
    assert [await next_item(result, asynchronous) for _ in items] == items
    await close_items(result, asynchronous)
    assert released == ["parse", "extract", "provider"]
