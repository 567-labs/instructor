from __future__ import annotations

from collections.abc import AsyncGenerator, Iterable
from contextlib import aclosing
from inspect import isawaitable
from itertools import pairwise
from typing import Any, TypeVar, cast

from pydantic import BaseModel

from instructor.v2.core.json import extract_json_from_stream, extract_json_from_stream_async
from instructor.v2.dsl.partial import Partial, PartialBase

T = TypeVar("T")


async def async_items(items: Iterable[T]) -> AsyncGenerator[T, None]:
    for item in items:
        yield item


async def collect_chunks(handler, events, asynchronous: bool, **options) -> list[str]:
    if asynchronous:
        return [chunk async for chunk in handler.extract_streaming_json_async(async_items(events), **options)]
    return list(handler.extract_streaming_json(events, **options))


M = TypeVar("M", bound=BaseModel)


def partial_api(model: type[M]) -> type[PartialBase[M]]:
    """Partial[M] is both a subclass of M and a source of streamed M instances."""
    return cast(type[PartialBase[M]], Partial[model])


async def stream(schema: type[M], chunks: Iterable[Any], asynchronous: bool, **options: Any) -> AsyncGenerator[M, None]:
    api = partial_api(schema)
    if asynchronous:
        async for item in api.model_from_chunks_async(async_items(chunks), **options):
            yield item
    else:
        for item in api.model_from_chunks(chunks, **options):
            yield item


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
