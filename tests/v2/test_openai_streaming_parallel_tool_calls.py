"""A streaming chunk may carry deltas for several parallel tool calls at once.

extract_streaming_json previously read only ``tool_calls[0]`` of every chunk, so
the fragments of every call after the first were silently discarded.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel

from instructor.v2.dsl.iterable import IterableModel
from instructor.v2.providers.openai.handlers import OpenAIToolsHandler
from tests.coverage._openai import chat_chunk
from tests.coverage._streams import async_items, parse_stream, partition


def _delta_chunk(*tool_calls: SimpleNamespace) -> Any:
    delta = SimpleNamespace(content=None, tool_calls=list(tool_calls))
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=None)])


def _call(index: int, name: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(index=index, id=f"call-{index}", function=SimpleNamespace(name=name, arguments=arguments))


def test_streaming_extractor_keeps_every_tool_call_in_a_chunk() -> None:
    handler = OpenAIToolsHandler()
    chunks = [
        _delta_chunk(_call(0, "_Foo", '{"name": "A'), _call(1, "_Foo", '{"name": "B')),
        _delta_chunk(_call(0, "_Foo", 'lice"}'), _call(1, "_Foo", 'ob"}')),
    ]

    parts = list(handler.extract_streaming_json(iter(chunks)))

    assert parts == ['{"name": "A', 'lice"}', '{"name": "B', 'ob"}']


def _sdk_event(parts):
    calls = [{"index": index, "type": "function", "function": {"arguments": args}} for index, args in parts]
    return chat_chunk({"tool_calls": calls})


async def test_interleaved_sdk_calls_parse_as_separate_items_sync_and_async():
    from instructor.v2.providers.openai.handlers import OpenAIToolsHandler

    class Item(BaseModel):
        name: str
        tags: list[str] = []

    chunks = [
        _sdk_event([(1, None), (0, '{"name":"A'), (1, '{"name":"B')]),
        _sdk_event([(1, 'ob","tags":["b"]}'), (0, 'da","tags":["a"]}')]),
    ]
    handler = OpenAIToolsHandler()
    model = IterableModel(Item)
    expected = [Item(name="Ada", tags=["a"]), Item(name="Bob", tags=["b"])]
    assert list(handler.parse_response(iter(chunks), model, stream=True)) == expected

    assert [item async for item in handler.parse_response(async_items(chunks), model, stream=True)] == expected
    assert "".join(handler.extract_streaming_json(iter(chunks), single_model=True)) == '{"name":"Ada","tags":["a"]}'


@pytest.mark.parametrize("indices", [(0, 1), (1, 2)])
async def test_incomplete_call_cannot_consume_another_calls_arguments(indices):
    from instructor.v2.core.errors import IncompleteOutputException

    class Item(BaseModel):
        name: str

    first, second = indices
    chunk = _sdk_event([(first, '{"name":'), (second, '"cross-call"}')])
    model = IterableModel(Item)
    handler = OpenAIToolsHandler()
    with pytest.raises(IncompleteOutputException):
        list(handler.parse_response(iter([chunk]), model, stream=True))

    async def events():
        yield chunk

    with pytest.raises(IncompleteOutputException):
        _ = [item async for item in handler.parse_response(events(), model, stream=True)]


@pytest.mark.parametrize("family", ["openai", "mistral", "xai"])
@given(names=st.lists(st.text(max_size=12), min_size=2, max_size=4), cut=st.integers(1, 20))
async def test_chat_streams_do_not_mix_interleaved_calls(family, names, cut):
    """ec68a915, 2e393c11. Shared prefixes and reordered deltas belong to different tools."""

    from instructor.v2.providers.mistral.handlers import MistralToolsHandler
    from instructor.v2.providers.xai.handlers import XAIToolsHandler

    class Record(BaseModel):
        name: str

    handler = {"openai": OpenAIToolsHandler, "mistral": MistralToolsHandler, "xai": XAIToolsHandler}[family]()
    model = IterableModel(Record)
    docs = [json.dumps({"tasks": [{"name": name}]}) for name in names]
    events = [
        _delta_chunk(*(_call(i, model.__name__, doc[:cut]) for i, doc in enumerate(docs))),
        _delta_chunk(
            *(
                _call(i, model.__name__, doc if family == "xai" else doc[cut:])
                for i, doc in reversed(list(enumerate(docs)))
            )
        ),
    ]
    if family == "mistral":
        events = [SimpleNamespace(data=e) for e in events]
    assert [item.name for item in handler.parse_response(iter(events), model, stream=True)] == names
    assert [item.name async for item in handler.parse_response(async_items(events), model, stream=True)] == names
    assert "".join(handler.extract_streaming_json(events, single_model=True)) == docs[0]


@given(items=st.lists(st.integers(), max_size=8), cuts=st.lists(st.integers(0, 1000), max_size=32))
async def test_mistral_scalar_streams_are_partition_independent(asynchronous, items, cuts):
    """d6561c7a. The async task stream yields the same items as the sync one."""
    from instructor.v2.providers.mistral.handlers import MistralToolsHandler

    model = IterableModel(int)
    fragments = partition(json.dumps({"tasks": items}), cuts)
    events = [SimpleNamespace(data=_delta_chunk(_call(0, model.__name__, fragment))) for fragment in fragments]
    assert await parse_stream(MistralToolsHandler(), model, events, asynchronous, stream=True) == items
