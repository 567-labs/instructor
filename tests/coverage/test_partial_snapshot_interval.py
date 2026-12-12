"""Partial streams retain their first and final updates at any cadence."""

import json
from collections.abc import AsyncGenerator, Generator
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel

from instructor import AsyncInstructor, Instructor, Mode, Provider
from instructor.v2.core.errors import IncompleteOutputException
from instructor.v2.core.patch import patch_v2
from instructor.v2.dsl.iterable import _ToolCallStart
from tests.coverage._openai import chat_chunk, value_reply
from tests.coverage._streams import async_items, collect_items, partial_api, stream


class Result(BaseModel):
    value: str


partial = partial_api(Result)


@given(st.text(max_size=40), st.integers(1, 64))
async def test_grouping_preserves_selected_snapshots(asynchronous, text: str, interval: int) -> None:
    chunks = list(json.dumps({"value": text}))
    baseline = list(partial.model_from_chunks(chunks))
    expected = baseline[::interval]
    if (len(chunks) - 1) % interval:
        expected.append(baseline[-1])

    assert [v async for v in stream(Result, chunks, asynchronous, snapshot_interval=interval)] == expected
    assert expected[-1].value == text


@given(st.integers(1, 64))
async def test_tool_boundaries_and_truncation_flush_before_error(asynchronous, interval: int) -> None:
    def source() -> Generator[str, None, None]:
        yield '{"value":"a'
        yield 'b"}'
        yield _ToolCallStart('{"value":"c')
        yield 'd"}'
        raise IncompleteOutputException()

    result = []
    with pytest.raises(IncompleteOutputException):
        async for value in stream(Result, source(), asynchronous, snapshot_interval=interval):
            result.append(value.value)
    assert result == ["a", "ab", "c", "cd"]


async def test_long_stream_bounds_work_and_counts_pending_input(asynchronous, monkeypatch):
    """#3185. The final fragment flushes below the growth threshold. Empty updates cost no space."""
    prefix = '{"value":"' + "a" * 8192
    chunks = [prefix, "", *("b" * 128), 'c"}']
    monkeypatch.setattr("instructor.v2.core.json.MAX_JSON_EXTRACTION_CHARS", sum(map(len, chunks)))
    values = [v.value async for v in stream(Result, chunks, asynchronous)]
    assert [len(v) for v in values] == [8192, 8320, 8321]
    assert values[-1] == json.loads("".join(chunks))["value"]
    with pytest.raises(ValueError, match="character limit"):
        _ = [v async for v in stream(Result, [*chunks, " "], asynchronous, snapshot_interval=1000)]


async def test_cadence_is_local_to_the_request(asynchronous):
    chunks = [chat_chunk({"content": value}) for value in ('{"value":"a', "b", "c", 'd"}')]
    sources = [async_items(chunks) if asynchronous else (c for c in chunks) for _ in range(3)]
    send = (AsyncMock if asynchronous else Mock)(side_effect=sources)
    create = patch_v2(func=send, mode=Mode.JSON, provider=Provider.OPENAI)
    client = (AsyncInstructor if asynchronous else Instructor)(None, create, Mode.JSON)
    slow = client.create_partial(Result, [], snapshot_interval=2)
    short = client.create_partial(Result, [], snapshot_interval=32)
    for result in (slow, short):
        assert isinstance(result, AsyncGenerator) == asynchronous
        first = await anext(result) if isinstance(result, AsyncGenerator) else next(result)
        assert first.value == "a"
    fast = await collect_items(client.create_partial(Result, []), asynchronous)
    assert [item.value for item in fast] == ["a", "ab", "abc", "abcd"]
    assert [item.value for item in await collect_items(slow, asynchronous)] == ["abc", "abcd"]
    if isinstance(short, AsyncGenerator):
        await short.aclose()
    else:
        short.close()
    assert all(getattr(s, "ag_frame" if asynchronous else "gi_frame") is None for s in sources)
    assert all(call.kwargs["stream"] and "snapshot_interval" not in call.kwargs for call in send.call_args_list)
    assert not hasattr(Result, "__instructor_snapshot_interval__")


@pytest.mark.parametrize("interval", [0, -1, True, None, 1.5, "2"])
def test_invalid_cadence_is_rejected_before_call(interval: Any) -> None:
    client = Instructor(client=None, create=Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="snapshot_interval"):
        client.create_partial(Result, [], snapshot_interval=interval)


def test_handler_replacement_only_affects_later_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """A request must use the parser paired with its original request handler."""
    from dataclasses import replace

    from instructor.v2.core.registry import mode_registry

    key = (Provider.OPENAI, Mode.JSON)
    original = mode_registry.get_handlers(*key)

    updated = replace(original, response_parser=Mock(return_value=Result(value="replacement")))

    def prepare(response_model, kwargs):
        monkeypatch.setitem(mode_registry._handlers, key, updated)
        return original.request_handler(response_model, kwargs)

    monkeypatch.setitem(mode_registry._handlers, key, replace(original, request_handler=prepare))
    client = Instructor(None, patch_v2(Mock(return_value=value_reply("original")), *key), mode=Mode.JSON)
    assert client.create(Result, []).value == "original"
    assert client.create(Result, []).value == "replacement"


def test_legacy_extraction_rejects_a_mode_without_an_event_decoder() -> None:
    with pytest.raises(TypeError, match="stream extractor"):
        list(partial.extract_json([], Mode.TOOLS))
