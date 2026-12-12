from __future__ import annotations

import json
import sys

import pytest
from hypothesis import example, given, strategies as st

from instructor.v2.core.json import (
    MAX_JSON_DEPTH,
    MAX_JSON_EXTRACTION_CHARS,
    extract_json_from_codeblock,
    extract_json_from_stream,
    extract_json_from_stream_async,
)
from instructor.v2.providers.openai.handlers import OpenAIMDJSONHandler
from tests.coverage._openai import chat_chunk
from tests.coverage._streams import async_items, collect_chunks, extract_json, partition


def _partition(text: str, chunk_size: int) -> list[str]:
    return [text[index : index + chunk_size] for index in range(0, len(text), chunk_size)]


@pytest.mark.parametrize("root", ["array", "object"])
def test_extreme_nesting_raises_a_bounded_error(root: str) -> None:
    # CPython can reject this in its decoder or return the complete tree for our depth check.
    depth = max(10_000, 2 * sys.getrecursionlimit())
    opener, closer = ("[", "]") if root == "array" else ('{"a":', "}")
    payload = opener * depth + "0" + closer * depth
    with pytest.raises(ValueError, match="JSON extraction nesting") as failure:
        extract_json_from_codeblock("```json\n" + payload + "\n```")
    assert (str(failure.value), type(failure.value.__cause__)) in {
        ("JSON extraction nesting limit exceeded", RecursionError),
        (f"JSON extraction nesting exceeds the {MAX_JSON_DEPTH} level limit", type(None)),
    }


@pytest.mark.parametrize("chunk_size", [MAX_JSON_EXTRACTION_CHARS + 1, 4096])
@pytest.mark.parametrize("framing", ["prose", "plain", "fenced"])
@pytest.mark.parametrize("extra_char", [False, True], ids=["at-limit", "over-limit"])
async def test_total_character_boundary(asynchronous: bool, chunk_size: int, framing: str, extra_char: bool) -> None:
    if framing == "prose":
        prefix, suffix = "", ""
    elif framing == "plain":
        prefix, suffix = 'before {"text":"', '"} after'
    else:
        prefix, suffix = '```json\n{"text":"', '"}\n```'
    padding = "é" * (MAX_JSON_EXTRACTION_CHARS + int(extra_char) - len(prefix) - len(suffix))
    text = prefix + padding + suffix
    chunks = _partition(text, chunk_size)

    if extra_char:
        with pytest.raises(ValueError, match="1 MiB character limit"):
            await extract_json(chunks, asynchronous)
    else:
        expected = "" if framing == "prose" else '{"text":"' + padding + '"}'
        assert await extract_json(chunks, asynchronous) == expected


async def test_budget_includes_characters_after_completion_and_fence_recovery(asynchronous):
    padding = " " * MAX_JSON_EXTRACTION_CHARS
    for chunks in (['{"a":1}', padding[7:], '{"b":2}'], ['```json\n{"a":1\n```' + padding]):
        with pytest.raises(ValueError, match="1 MiB character limit"):
            await extract_json(chunks, asynchronous)


@pytest.mark.parametrize("chunk_size", [1, 17, 4096])
@pytest.mark.parametrize("fenced", [False, True], ids=["plain", "fenced"])
@pytest.mark.parametrize("root", ["array", "object"])
async def test_depth_boundary_and_129th_opener_at_eof(
    asynchronous: bool, chunk_size: int, fenced: bool, root: str
) -> None:
    opener, closer = ("[", "]") if root == "array" else ('{"a":', "}")
    prefix = "```json\n" if fenced else ""
    opened = opener * MAX_JSON_DEPTH
    complete = opened + "0" + closer * MAX_JSON_DEPTH
    suffix = "\n```" if fenced else ""
    assert await extract_json(_partition(prefix + complete + suffix, chunk_size), asynchronous) == complete
    assert await extract_json(_partition(prefix + opened, chunk_size), asynchronous) == opened
    # Reject on the 129th opener even if it is the final character.
    for nested in (opened + opener[0], opener + complete + closer):
        with pytest.raises(ValueError, match="128 level limit"):
            await extract_json(_partition(prefix + nested, chunk_size), asynchronous)


@pytest.mark.parametrize("chunk_size", [1, 19, 4096])
async def test_quoted_delimiters_and_escaped_quotes_do_not_increase_depth(asynchronous: bool, chunk_size: int) -> None:
    value = "{" * (MAX_JSON_DEPTH + 1) + '\\"```' + "]" * (MAX_JSON_DEPTH + 1)
    payload = "[" * (MAX_JSON_DEPTH - 1) + json.dumps({"text": value}) + "]" * (MAX_JSON_DEPTH - 1)
    text = "```json\n" + payload + "\n```"
    assert await extract_json(_partition(text, chunk_size), asynchronous) == payload


@pytest.mark.parametrize("chunk_size", [1, 13, 4096])
async def test_depth_resets_between_objects_without_dropping_candidates(asynchronous: bool, chunk_size: int) -> None:
    first = "[" * MAX_JSON_DEPTH + "0" + "]" * MAX_JSON_DEPTH
    second = '{"text":"[quoted]"}'
    assert await extract_json(_partition(first + second, chunk_size), asynchronous) == (first + second)


@pytest.mark.parametrize("fenced", [False, True], ids=["plain", "fenced"])
async def test_output_is_visible_before_requesting_more_input(asynchronous, fenced):
    first, second = '{"a":1}', '{"b":2}'
    seen = []

    def chunks():
        yield "```json\n" + first if fenced else first
        assert seen == list(first)
        yield second + "\n```" if fenced else second

    if asynchronous:
        async for part in extract_json_from_stream_async(async_items(chunks()), prefer_fenced=fenced):
            seen.append(part)
    else:
        seen.extend(extract_json_from_stream(chunks(), prefer_fenced=fenced))
    assert seen == list(first + second)


@pytest.mark.parametrize("case", ["valid", "size-at-limit", "size", "depth-at-limit", "depth"])
async def test_bounds_propagate_through_raw_openai_sdk_chunks(asynchronous: bool, case: str) -> None:
    first = '{"text":"[quoted]"}'
    second = '{"number":2}'
    text_chunks = ["```json\n", first, second, "\n```"]
    expected = first + second
    if case == "size-at-limit":
        text_chunks = [" " * (MAX_JSON_EXTRACTION_CHARS - len(first)), first]
        expected = first
    elif case == "size":
        text_chunks = [" " * MAX_JSON_EXTRACTION_CHARS, " "]
    elif case == "depth-at-limit":
        expected = "[" * MAX_JSON_DEPTH + "0" + "]" * MAX_JSON_DEPTH
        text_chunks = _partition(expected, 17)
    elif case == "depth":
        text_chunks = ["[" * MAX_JSON_DEPTH, "["]
    raw = [chat_chunk({"content": text}) for text in text_chunks]
    handler = OpenAIMDJSONHandler()
    if case in {"valid", "size-at-limit", "depth-at-limit"}:
        assert "".join(await collect_chunks(handler, raw, asynchronous)) == expected
    else:
        message = "1 MiB character limit" if case == "size" else "128 level limit"
        with pytest.raises(ValueError, match=message):
            await collect_chunks(handler, raw, asynchronous)


@given(
    st.text(max_size=32),
    st.text(alphabet='雪🦚`"{}[]\\abc\n', max_size=55) | st.text(max_size=32),
    st.lists(st.integers(0, 1000), max_size=20),
)
@example("injected", '雪🦚`"{}[]\\abc\n', [1, 35, 101])
async def test_bulk_and_single_character_scans_agree(asynchronous, injected, value, cuts):
    """58e2e870, ca4372f1, c0ff0136, 2e393c11. Only the fenced answer survives chunk boundaries."""
    payload = json.dumps({"text": "雪" * 64 + value + "🦚" * 64}, ensure_ascii=False)
    document = json.dumps({"text": injected}) + "\n```json\n" + payload + "\n```"
    assert extract_json_from_codeblock(document) == payload
    chunks = partition(document, cuts)
    for options in ({}, {"single_model": True}, {"_group_candidates": True}):
        assert await extract_json(chunks, asynchronous, **options) == payload
    assert list(extract_json_from_stream([document])) == list(payload)
