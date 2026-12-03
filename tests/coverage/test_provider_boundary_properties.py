"""Properties of stream boundaries and remote media destinations."""

import asyncio
from ipaddress import IPv6Address
from types import SimpleNamespace

import pytest
from hypothesis import given, strategies as st

from instructor.v2.core.errors import IncompleteOutputException
from instructor.v2.core.remote import RemoteFetchError, _validate_public_url
from instructor.v2.dsl.iterable import _ToolCallStart
from instructor.v2.providers.openai.handlers import OpenAIToolsHandler

from tests.coverage._streams import async_items


@given(
    st.lists(st.tuples(st.integers(0, 4), st.text(max_size=16)), max_size=20),
    st.booleans(),
)
def test_calls_flush_in_index_order_before_truncation(
    fragments: list[tuple[int, str]], single: bool
) -> None:
    """ec68a915. Interleaved calls must retain both boundaries and fragment order."""
    chunks = []
    for index, text in fragments:
        call = SimpleNamespace(index=index, function=SimpleNamespace(arguments=text))
        choice = SimpleNamespace(delta=SimpleNamespace(tool_calls=[call]))
        chunks.append(SimpleNamespace(choices=[choice]))
    chunks.append(SimpleNamespace(choices=[SimpleNamespace(finish_reason="length")]))
    expected = []
    for index in range(1 if single else 5):
        group = [text for i, text in fragments if i == index]
        expected.extend((text, index > 0 and n == 0) for n, text in enumerate(group))

    handler = OpenAIToolsHandler()
    sync_result = []
    with pytest.raises(IncompleteOutputException):
        for part in handler.extract_streaming_json(
            chunks, single_model=single, require_complete=True
        ):
            sync_result.append((part, isinstance(part, _ToolCallStart)))

    async def check_async() -> None:
        async_result = []
        with pytest.raises(IncompleteOutputException):
            async for part in handler.extract_streaming_json_async(
                async_items(chunks), single_model=single, require_complete=True
            ):
                async_result.append((part, isinstance(part, _ToolCallStart)))
        assert async_result == expected

    assert sync_result == expected
    asyncio.run(check_async())


@given(st.integers(0, 2**24 - 1))
def test_ipv6_wrappers_cannot_hide_private_media_destinations(suffix: int) -> None:
    """01469b69. The destination remains private across IPv6 transition formats."""
    private = (10 << 24) | suffix
    for prefix, bits in (
        ("::", private),
        ("::ffff:0:0", private),
        ("64:ff9b::", private),
        ("64:ff9b:1::", private),
        ("2002::", private << 80),
        ("2001:0:808:808::", private ^ 0xFFFFFFFF),
    ):
        host = IPv6Address(int(IPv6Address(prefix)) | bits)
        with pytest.raises(RemoteFetchError, match="non-public"):
            _validate_public_url(f"https://[{host}]/image")


@given(st.integers(1, 1000))
def test_async_iterable_keeps_explicit_token_budget(budget: int) -> None:
    from collections.abc import Iterable
    from typing import Any, cast

    from instructor import AsyncInstructor

    async def echo(**request: Any) -> Any:
        assert request["stream"] is True
        return async_items([request["token_budget"]])

    async def run() -> None:
        client = AsyncInstructor(client=None, create=echo, token_budget=budget + 1)
        stream = await client.create(
            response_model=cast(Any, Iterable[int]), messages=[], token_budget=budget
        )
        assert [item async for item in stream] == [budget]

    asyncio.run(run())
