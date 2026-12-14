"""A streaming chunk may carry deltas for several parallel tool calls at once.

extract_streaming_json previously read only ``tool_calls[0]`` of every chunk, so
the fragments of every call after the first were silently discarded.
"""

from __future__ import annotations

import json

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel

from instructor import Mode, Provider
from instructor.v2.core.registry import mode_registry
from instructor.v2.dsl.iterable import IterableModel
from instructor.v2.providers.openai.handlers import OpenAIToolsHandler
from tests.coverage._openai import chat_chunk
from tests.coverage._streams import collect_chunks, parse_stream
from tests.v2._answers import User


def _sdk_event(parts, name=None, family="openai"):
    calls = [
        dict(index=i, id=f"call-{i}" if name else None, type="function", function=dict(name=name, arguments=text))
        for i, text in parts
    ]
    if family == "mistral":
        from tests.coverage._mistral import event

        return event(tool_calls=calls)
    return chat_chunk({"tool_calls": calls})


def test_streaming_extractor_keeps_every_tool_call_in_a_chunk() -> None:
    handler = OpenAIToolsHandler()
    chunks = [
        _sdk_event([(0, '{"name": "A'), (1, '{"name": "B')], "_Foo"),
        _sdk_event([(0, 'lice"}'), (1, 'ob"}')], "_Foo"),
    ]

    parts = list(handler.extract_streaming_json(iter(chunks)))

    assert parts == ['{"name": "A', 'lice"}', '{"name": "B', 'ob"}']


async def test_interleaved_sdk_calls_parse_as_separate_items_sync_and_async(asynchronous):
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
    assert await parse_stream(handler, model, iter(chunks), asynchronous, stream=True) == expected
    parts = await collect_chunks(handler, iter(chunks), asynchronous, single_model=True)
    assert "".join(parts) == '{"name":"Ada","tags":["a"]}'


@pytest.mark.parametrize("indices", [(0, 1), (1, 2)])
async def test_incomplete_call_cannot_consume_another_calls_arguments(indices, asynchronous):
    from instructor.v2.core.errors import IncompleteOutputException

    first, second = indices
    chunk = _sdk_event([(first, '{"name":'), (second, '"cross-call"}')])
    with pytest.raises(IncompleteOutputException):
        await parse_stream(OpenAIToolsHandler(), IterableModel(User), iter([chunk]), asynchronous, stream=True)


@pytest.mark.parametrize("family", ["openai", "mistral", "xai"])
@given(names=st.lists(st.text(max_size=12), min_size=2, max_size=4), cut=st.integers(1, 20))
async def test_chat_streams_do_not_mix_interleaved_calls(family, asynchronous, names, cut):
    """ec68a915, 2e393c11. Shared prefixes and reordered deltas belong to different tools."""
    handler_type = mode_registry.get_handler_class(Provider(family), Mode.TOOLS)
    assert handler_type
    handler = handler_type()
    model = IterableModel(User)
    docs = [json.dumps({"tasks": [{"name": name}]}) for name in names]
    heads = [(i, doc[:cut]) for i, doc in enumerate(docs)]
    tails = [(i, doc if family == "xai" else doc[cut:]) for i, doc in enumerate(docs)]
    events = [_sdk_event(parts, model.__name__, family) for parts in (heads, tails[::-1])]
    items = await parse_stream(handler, model, iter(events), asynchronous, stream=True)
    assert [item.name for item in items] == names
    assert "".join(await collect_chunks(handler, events, asynchronous, single_model=True)) == docs[0]
