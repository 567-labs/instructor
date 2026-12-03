"""Partial streams retain their first and final updates at any cadence."""

import asyncio
import json
from collections.abc import AsyncGenerator, Generator
from types import SimpleNamespace
from typing import Any, cast

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel

from instructor import AsyncInstructor, Instructor, Mode, Partial, Provider
from instructor.v2.core.errors import IncompleteOutputException
from instructor.v2.core.patch import patch_v2
from instructor.v2.dsl.iterable import _ToolCallStart
from tests.coverage._streams import async_items


class Result(BaseModel):
    value: str


partial = cast(Any, Partial[Result])


@given(st.text(max_size=40), st.integers(1, 64))
def test_grouping_preserves_selected_snapshots(text: str, interval: int) -> None:
    chunks = list(json.dumps({"value": text}))
    baseline = list(partial.model_from_chunks(chunks))
    expected = baseline[::interval]
    if (len(chunks) - 1) % interval:
        expected.append(baseline[-1])

    async def run() -> list[Result]:
        return [
            v
            async for v in partial.model_from_chunks_async(
                async_items(chunks), snapshot_interval=interval
            )
        ]

    assert (
        list(partial.model_from_chunks(chunks, snapshot_interval=interval)) == expected
    )
    assert asyncio.run(run()) == expected
    assert expected[-1].value == text


def test_tool_boundaries_and_truncation_flush_before_error() -> None:
    def source() -> Generator[str, None, None]:
        yield '{"value":"a'
        yield 'b"}'
        yield _ToolCallStart('{"value":"c')
        yield 'd"}'
        raise IncompleteOutputException()

    expected = ["a", "ab", "c", "cd"]
    result = []
    with pytest.raises(IncompleteOutputException):
        for value in partial.model_from_chunks(source(), snapshot_interval=32):
            result.append(value.value)
    assert result == expected

    async def run() -> None:
        result = []
        with pytest.raises(IncompleteOutputException):
            async for value in partial.model_from_chunks_async(
                async_items(source()), snapshot_interval=32
            ):
                result.append(value.value)
        assert result == expected

    asyncio.run(run())


def events(**kwargs: Any) -> Generator[Any, None, None]:
    assert "snapshot_interval" not in kwargs
    assert kwargs["stream"]
    for chunk in ('{"value":"a', "b", "c", 'd"}'):
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=chunk))]
        )


def test_cadence_is_local_to_the_request() -> None:
    client = Instructor(
        client=None,
        create=patch_v2(func=events, mode=Mode.JSON, provider=Provider.OPENAI),
        mode=Mode.JSON,
    )
    slow = client.create_partial(Result, [], snapshot_interval=2)
    assert next(slow).value == "a"
    assert [v.value for v in client.create_partial(Result, [])] == [
        "a",
        "ab",
        "abc",
        "abcd",
    ]
    assert [v.value for v in slow] == ["abc", "abcd"]
    assert not hasattr(Result, "__instructor_snapshot_interval__")


@pytest.mark.asyncio
async def test_async_cadence_and_early_close() -> None:
    closed = []

    async def create(**kwargs: Any) -> AsyncGenerator[Any, None]:
        async def stream() -> AsyncGenerator[Any, None]:
            try:
                for chunk in events(**kwargs):
                    yield chunk
            finally:
                closed.append(True)

        return stream()

    client = AsyncInstructor(
        client=None,
        create=patch_v2(func=create, mode=Mode.JSON, provider=Provider.OPENAI),
        mode=Mode.JSON,
    )
    short = client.create_partial(Result, [], snapshot_interval=32)
    assert (await anext(short)).value == "a"
    assert [
        v.value async for v in client.create_partial(Result, [], snapshot_interval=2)
    ] == ["a", "abc", "abcd"]
    await short.aclose()
    assert len(closed) == 2


@pytest.mark.parametrize("interval", [0, -1, True, None, 1.5, "2"])
def test_invalid_cadence_is_rejected_before_call(interval: Any) -> None:
    client = Instructor(client=None, create=events)
    with pytest.raises(ValueError, match="snapshot_interval"):
        client.create_partial(Result, [], snapshot_interval=interval)


def test_handler_replacement_only_affects_later_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request must use the parser paired with its original request handler."""
    from dataclasses import replace
    from instructor.v2.core.registry import mode_registry

    key = (Provider.OPENAI, Mode.JSON)
    original = mode_registry.get_handlers(*key)

    def replacement(**_: Any) -> Result:
        return Result(value="replacement")

    def prepare(**kwargs: Any) -> Any:
        monkeypatch.setitem(
            mode_registry._handlers,
            key,
            replace(original, response_parser=cast(Any, replacement)),
        )
        return original.request_handler(**kwargs)

    def create(**_: Any) -> Any:
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content='{"value":"original"}'),
                )
            ]
        )

    monkeypatch.setitem(
        mode_registry._handlers,
        key,
        replace(original, request_handler=cast(Any, prepare)),
    )
    client = Instructor(
        client=None,
        create=patch_v2(func=create, mode=Mode.JSON, provider=Provider.OPENAI),
        mode=Mode.JSON,
    )
    assert client.create(Result, []).value == "original"
    assert client.create(Result, []).value == "replacement"
