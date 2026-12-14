from __future__ import annotations

from collections.abc import AsyncGenerator, Iterable
from contextlib import aclosing
from inspect import isawaitable
from itertools import accumulate, pairwise
from typing import Any, TypeVar, cast
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel

from instructor import Mode, Provider
from instructor.v2.core.json import extract_json_from_stream, extract_json_from_stream_async
from instructor.v2.dsl.partial import Partial, PartialBase

T = TypeVar("T")


async def async_items(items: Iterable[T]) -> AsyncGenerator[T, None]:
    for item in items:
        yield item


def mock_call(asynchronous: bool, **kwargs: Any) -> Mock:
    return (AsyncMock if asynchronous else Mock)(**kwargs)


def stream_source(items: Iterable[T], asynchronous: bool):
    """Produce a closable generator in the protocol the caller requested."""
    return async_items(items) if asynchronous else (item for item in items)


async def next_item(items, asynchronous: bool) -> Any:
    return await anext(items) if asynchronous else next(items)


async def close_items(items, asynchronous: bool) -> None:
    await resolve(items.aclose() if asynchronous else items.close(), asynchronous)


async def collect_chunks(handler, events, asynchronous: bool, **options) -> list[str]:
    if asynchronous:
        return [chunk async for chunk in handler.extract_streaming_json_async(async_items(events), **options)]
    return list(handler.extract_streaming_json(events, **options))


M = TypeVar("M", bound=BaseModel)


def partial_api(model: type[M]) -> type[PartialBase[M]]:
    """Partial[M] is both a subclass of M and a source of streamed M instances."""
    return cast(type[PartialBase[M]], Partial[model])


def stream(
    schema: type[M] | type[PartialBase[M]], chunks: Iterable[Any], asynchronous: bool, **options: Any
) -> AsyncGenerator[M, None]:
    api = schema if issubclass(schema, PartialBase) else partial_api(schema)
    if asynchronous:
        return api.model_from_chunks_async(async_items(chunks), **options)
    return async_items(api.model_from_chunks(chunks, **options))


async def parse_stream(handler, model, events, asynchronous: bool, **options) -> list[Any]:
    """Enforce the expected iteration protocol, even on an empty stream."""
    data = async_items(events) if asynchronous else events
    items = handler.parse_response(data, model, **options)
    return await collect_items(items, asynchronous)


async def resolve(result: Any, asynchronous: bool) -> Any:
    assert isawaitable(result) == asynchronous
    return await result if asynchronous else result


def partition(document: str, cuts: list[int]) -> list[str]:
    positions = [0, *sorted(i % (len(document) + 1) for i in cuts), len(document)]
    return [document[left:right] for left, right in pairwise(positions)]


async def collect_items(items, asynchronous: bool) -> list[Any]:
    return [item async for item in items] if asynchronous else list(items)


async def extract_json(chunks: Iterable[str], asynchronous: bool, **options) -> str:
    if asynchronous:
        async with (
            aclosing(async_items(chunks)) as raw,
            aclosing(extract_json_from_stream_async(raw, **options)) as extracted,
        ):
            return "".join([char async for char in extracted])
    return "".join(extract_json_from_stream(chunks, **options))


def tool_name(provider, request) -> str:
    (tool,) = request["tools"]
    return (tool if provider is Provider.ANTHROPIC else tool["function"])["name"]


def chat_events(provider, mode, name, parts):
    """Wrap answer fragments in the SDK events consumed by each handler."""
    if provider is Provider.ANTHROPIC:
        types = pytest.importorskip("anthropic.types")
        kind, field = ("input_json_delta", "partial_json") if mode is Mode.TOOLS else ("text_delta", "text")
        return [
            types.RawContentBlockDeltaEvent.model_validate(
                {"type": "content_block_delta", "index": 0, "delta": {"type": kind, field: part}}
            )
            for part in parts
        ]

    from tests.coverage._openai import chat_chunk, response_deltas, tool_chunks

    match mode:
        case Mode.RESPONSES_TOOLS:
            return response_deltas("call_local", *parts)
        case Mode.TOOLS if provider is Provider.XAI:
            return tool_chunks(*accumulate(parts), name=name)
        case Mode.TOOLS:
            chunks = tool_chunks(*parts, name=name)
        case _:
            chunks = [chat_chunk({"content": part}) for part in parts]
    if provider is Provider.MISTRAL:
        from tests.coverage._mistral import models

        return [models.CompletionEvent.model_validate({"data": c.model_dump(exclude_unset=True)}) for c in chunks]
    return chunks
