"""Legacy iterable models can supply their own sync and async stream parsers."""

import pytest
from pydantic import BaseModel

from instructor.dsl.iterable import IterableBase
from instructor.dsl.response_list import ListResponse
from instructor.mode import Mode
from instructor.processing.response import process_response, process_response_async
from instructor.utils.core import prepare_response_model
from tests.coverage._streams import async_items, collect_items, resolve
from tests.v2._answers import User


class Custom(BaseModel, IterableBase[int]):
    tasks: list[int]

    @classmethod
    def from_response(cls, _completion, **_kwargs):
        return cls(tasks=[1, 2])

    @classmethod
    def from_streaming_response(cls, *_args, mode=None, **_kwargs):
        assert mode is Mode.TOOLS
        yield from [1, 2]

    @classmethod
    def from_streaming_response_async(cls, *_args, mode=None, **_kwargs):
        assert mode is Mode.TOOLS
        return async_items([1, 2])


@pytest.mark.parametrize("stream", [False, True])
async def test_custom_model_returns_lazy_stream_or_list_with_raw_response(asynchronous, stream):
    raw = async_items([object()]) if asynchronous and stream else object()
    parse = process_response_async if asynchronous else process_response
    result = await resolve(parse(raw, response_model=Custom, stream=stream), asynchronous)
    if stream:
        assert await collect_items(result, asynchronous) == [1, 2]
    else:
        assert isinstance(result, ListResponse) and result == [1, 2]
        assert result._raw_response is raw


def test_prepare_response_model_treats_list_as_iterable_model():
    prepared = prepare_response_model(list[User])
    assert prepared is not None and issubclass(prepared, IterableBase)
