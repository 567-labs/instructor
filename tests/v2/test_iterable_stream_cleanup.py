"""Iterable and Partial streaming release real SDK responses on early exit and errors."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncGenerator, Iterator
from typing import Any, cast

import pytest
from hypothesis import given, settings, strategies as st
from pydantic import BaseModel, Field, ValidationError

import instructor
from instructor import Mode
from tests import openai_http as httpx
from tests._http_server import QuietHandler, serve
from tests._models import turn
from tests.coverage._openai import chat_chunk
from tests.coverage._streams import chat_events, collect_items, resolve


class Item(BaseModel):
    value: int = Field(ge=0)


MODES = [Mode.TOOLS, Mode.JSON, Mode.JSON_SCHEMA, Mode.MD_JSON, Mode.RESPONSES_TOOLS]


def stream_body(mode: Mode, invalid: bool) -> bytes:
    first = -1 if invalid else 1
    fragments = [f'{{"tasks":[{{"value":{first}}}', ',{"value":2}]}']
    if mode == Mode.MD_JSON:
        fragments = ["```json\n" + fragments[0], fragments[1] + "\n```"]
    events = chat_events(instructor.Provider.OPENAI, mode, "IterableItem", fragments)
    return b"".join(event_bytes(event) for event in events) + b"data: [DONE]\n\n"


def event_bytes(event: BaseModel) -> bytes:
    return f"data: {event.model_dump_json(exclude_unset=True)}\n\n".encode()


@pytest.fixture
def stream_endpoint(mode: Mode, outcome: str) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    calls: list[dict[str, Any]] = []
    body = stream_body(mode, outcome == "validation-error")
    release = threading.Event()

    class Handler(QuietHandler):
        def do_POST(self) -> None:
            calls.append({"path": self.path, "body": self.read_json()})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if outcome == "cancel":
                prefix, suffix = body.split(b"data: [DONE]", 1)
                self.wfile.write(prefix)
                self.wfile.flush()
                release.wait()
                try:
                    self.wfile.write(b"data: [DONE]" + suffix)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.wfile.write(body)

    with serve(Handler) as url:
        try:
            yield url + "/v1", calls
        finally:
            release.set()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "asynchronous,outcome",
    [
        (async_, outcome)
        for async_ in (True, False)
        for outcome in ("close", "unread", "validation-error", "exhausted", "reuse", "cancel")
        if async_ or outcome != "cancel"
    ],
)
async def test_iterable_releases_the_only_connection(stream_endpoint, mode, outcome, asynchronous):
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
    raw: list[Any] = []
    client.on("completion:response", raw.append)
    count = 2 if outcome == "reuse" else 1
    expected = [Item(value=1), Item(value=2)]
    try:
        for _ in range(count):
            items = client.create_iterable(messages=turn("extract"), response_model=Item, max_retries=0)
            if outcome == "validation-error":
                with pytest.raises(ValidationError):
                    await collect_items(items, asynchronous)
            elif outcome == "exhausted":
                assert await collect_items(items, asynchronous) == expected
            elif outcome == "cancel":
                await cancel_last_read(items, expected)
            else:
                if outcome != "unread":
                    first = await anext(items) if asynchronous else next(items)
                    assert first == expected[0] and not raw[-1].response.is_closed
                await resolve(items.aclose() if asynchronous else items.close(), asynchronous)
                if asynchronous and outcome == "unread":
                    assert not calls and not raw  # Async requests start on first iteration.
                    return
            assert raw[-1].response.is_closed
        assert len(calls) == len(raw) == count
        path = "/v1/responses" if mode == Mode.RESPONSES_TOOLS else "/v1/chat/completions"
        assert all(call["path"] == path and call["body"]["stream"] for call in calls)
    finally:
        for resource in (*raw, client.client):
            await resolve(resource.close(), asynchronous)


async def cancel_last_read(items, expected):
    for item in expected:
        assert await anext(items) == item
    pending = asyncio.create_task(anext(items))
    await asyncio.sleep(0)  # Enter the blocked read before cancelling it.
    assert not pending.done()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending


class _Source:
    """Async chunk source without any close hook."""

    def __init__(self, chunks: list[str]) -> None:
        self._chunks = iter(chunks)

    def __aiter__(self) -> _Source:
        return self

    async def __anext__(self) -> str:
        try:
            return next(self._chunks)
        except StopIteration:
            raise StopAsyncIteration from None


class _SyncClosingSource(_Source):
    """Async chunk source whose only close hook is synchronous."""

    closed = False

    def close(self) -> None:
        self.closed = True


async def _passthrough(chunks: Any) -> AsyncGenerator[str, None]:
    async for chunk in chunks:
        yield chunk


@pytest.mark.parametrize("source_kind", ["async-generator", "sync-close", "no-close"])
@pytest.mark.parametrize(
    ("dsl", "chunks"), [("partial", ['{"value":1', "}"]), ("iterable", ['{"tasks":[{"value":1}', ',{"value":2}]}'])]
)
async def test_async_dsl_stream_closes_source_on_early_exit(dsl: str, chunks: list[str], source_kind: str) -> None:
    from instructor.v2.dsl.iterable import IterableModel
    from instructor.v2.dsl.partial import Partial

    finalized: list[bool] = []

    async def generator() -> AsyncGenerator[str, None]:
        try:
            for chunk in chunks:
                yield chunk
        finally:
            finalized.append(True)

    source: Any = {
        "async-generator": generator,
        "sync-close": lambda: _SyncClosingSource(chunks),
        "no-close": lambda: _Source(chunks),
    }[source_kind]()
    model = cast(Any, Partial[Item] if dsl == "partial" else IterableModel(Item))
    items = model.from_streaming_response_async(source, stream_extractor=_passthrough)

    assert (await items.__anext__()).value == 1
    await items.aclose()

    if source_kind == "async-generator":
        assert finalized == [True]
    elif source_kind == "sync-close":
        assert source.closed


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("unread", [False, True])
async def test_async_partial_releases_even_an_unread_sdk_response(direct, unread):
    consumed: list[str] = []
    raw: list[Any] = []

    async def body():
        for part in ['{"value": 1', "}"]:
            consumed.append(part)
            yield event_bytes(chat_chunk({"content": part}))
        yield b"data: [DONE]\n\n"

    def reply(_request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body())

    async with httpx.connected("http://local.invalid/v1", True, reply) as sdk:
        client = instructor.from_openai(sdk, mode=Mode.JSON, model="local")
        assert isinstance(client, instructor.AsyncInstructor)
        client.on("completion:response", raw.append)
        turns = turn("extract")
        if direct:
            items = await client.create(response_model=instructor.Partial[Item], messages=turns, stream=True)
            assert raw and not raw[0].response.is_closed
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


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("dsl", [instructor.IterableModel(Item), instructor.Partial[Item]])
@given(items=st.lists(st.text(max_size=16), min_size=1, max_size=6))
@settings(max_examples=20)
async def test_closing_a_stream_releases_custom_decoders_in_reverse_order(dsl, asynchronous, items):
    released = []
    retained = []  # Cleanup must not depend on reference counting or the event loop's GC hooks.

    def wrap(label, source):
        def sync():
            try:
                for item in source:
                    yield str(item)
            finally:
                released.append(label)

        async def async_():
            try:
                async for item in source:
                    yield str(item)
            finally:
                released.append(label)

        result = async_() if asynchronous else sync()
        retained.append(result)
        return result

    native = _Source([*items, "unread"]) if asynchronous else [*items, "unread"]
    read = dsl.from_streaming_response_async if asynchronous else dsl.from_streaming_response
    result = read(wrap("provider", native), lambda s: wrap("extract", s), lambda s: wrap("parse", s))
    assert [await anext(result) if asynchronous else next(result) for _ in items] == items
    await resolve(result.aclose() if asynchronous else result.close(), asynchronous)
    assert released == ["parse", "extract", "provider"]
