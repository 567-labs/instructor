"""Transport splits must preserve context-aware control repair and final validation."""

import json
from collections.abc import Iterator

import pytest
from hypothesis import example, given, strategies as st
from jiter import from_json
from pydantic import BaseModel, Field, ValidationError, model_validator

from tests.coverage._streams import partial_api, stream


class Positive(BaseModel):
    n: int = Field(gt=0)


class PositiveValidator(BaseModel):
    n: int

    @model_validator(mode="after")
    def require_positive(self):
        if self.n <= 0:
            raise ValueError("n must be positive")
        return self


class Text(BaseModel):
    text: str


class TextPositive(Text, Positive):
    pass


class Nested(BaseModel):
    values: list[str]


class Payload(Text):
    nested: Nested
    labels: dict[str, str]


def chunkings(raw: str) -> Iterator[list[str]]:
    yield [raw]
    yield list(raw)
    for split in range(len(raw) + 1):
        yield [raw[:split], raw[split:]]


async def check_splits(model, raw, asynchronous, expected):
    wrapped = partial_api(model)
    for chunks in chunkings(raw):
        items = stream(wrapped, chunks, asynchronous)
        if isinstance(expected, type):
            with pytest.raises(expected):
                _ = [item async for item in items]
        else:
            assert [item async for item in items][-1].model_dump() == expected


@pytest.mark.parametrize("control", ["\x7f", "\x85", "\x9f"])
@pytest.mark.parametrize("model", [Positive, PositiveValidator])
async def test_outside_repair_preserves_completed_validation(control, model, asynchronous):
    for raw in ('|{"n":1}', '{|"n":1}', '{"n"|:1}', '{"n":|1}', '{"n":1|}', '{"n":1,|"extra":0}', '{"n":1}|'):
        await check_splits(model, raw.replace("|", control), asynchronous, {"n": 1})
    for raw in ('{"n":-1|}', '{"n":-1}|'):
        await check_splits(model, raw.replace("|", control), asynchronous, ValidationError)


@pytest.mark.parametrize("control", ["\x7f", "\x85", "\x9f"])
async def test_nested_unicode_and_split_escapes(control, asynchronous):
    values = ["\\" * n + suffix for suffix in ('"' + control + "雪🙂", control) for n in range(3)]
    expected = {
        "text": control + "\u2028\u2029é",
        "nested": {"values": values},
        "labels": {values[1]: values[2], control: control},
    }
    for ascii_only in (False, True):
        raw = json.dumps(expected, ensure_ascii=ascii_only, separators=(",", ":"))
        await check_splits(Payload, raw, asynchronous, Payload.model_validate_json(raw).model_dump())
    for suffix in ("n", '"', "\\"):
        raw = '{"text":"a\\' + control + suffix + 'z","n":-1}'
        await check_splits(TextPositive, raw, asynchronous, ValueError)


@pytest.mark.parametrize("escaped", [False, True])
@pytest.mark.parametrize("size", [1, 3, 1000])
async def test_control_characters(asynchronous: bool, escaped: bool, size: int):
    c0 = "".join(map(chr, range(32)))
    c1 = "".join(map(chr, range(127, 160)))
    expected = Payload(nested=Nested(values=[]), text=c0 if escaped else "", labels={c1: c1})
    raw = json.dumps(expected.model_dump(), ensure_ascii=escaped)
    if not escaped:
        raw = raw.replace('""', '"' + c0 + '"', 1)
    raw = "{" + c1 + raw[1:]
    chunks = [raw[i : i + size] for i in range(0, len(raw), size)]
    values = [v async for v in stream(Payload, chunks, asynchronous)]
    assert len(values) == len(chunks)
    assert values[-1] == expected


async def test_c0_removed_before_escape_tracking(asynchronous):
    controls = "".join(map(chr, range(32)))
    expected = {
        "text": 'a\\"\x7fb',
        "nested": {"values": ['\\"\x85', "\\\\\x9f", "\x00\n\t"]},
        "labels": {'\\"\x7f': "\\\x85"},
    }
    clean = json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
    raw = clean[:-1].replace("\\", "\\" + controls)
    await check_splits(Payload, controls + raw + controls + "}" + controls + "\x7f", asynchronous, expected)


@given(code=st.integers(0, 31))
@example(code=0)
@example(code=10)
@example(code=31)
async def test_raw_and_escaped_controls(asynchronous, code):
    """ccfa60a8, 723629d5. Remove raw C0 but preserve the corresponding JSON escape."""
    expected = {"text": f"a{chr(code)}b"}
    await check_splits(Text, '{"text":"a' + chr(code) + 'b"}', asynchronous, {"text": "ab"})
    await check_splits(Text, json.dumps(expected), asynchronous, expected)


async def test_incomplete_streams_defer_validation(asynchronous):
    for raw in ('{"n":-1', '{"n":-1,', '{"n":', "{"):
        await check_splits(Positive, raw, asynchronous, {"n": -1 if "-1" in raw else None})
    for raw in ('{"n":-1,"text":"unfinished', '{"n":-1,"text":"backslash\\', '{"n":-1,"text":"escaped\\"'):
        expected = from_json(raw.encode(), partial_mode="trailing-strings")
        await check_splits(TextPositive, raw, asynchronous, {"n": -1, "text": expected.get("text")})


@given(number=st.integers())
async def test_interleaving_and_skipped_chunks_preserve_escape_state(asynchronous, number):
    """a3ad1a50. Missing and unprintable deltas cannot consume a pending escape."""

    class BadString:
        def __str__(self):
            raise ValueError("not stringifiable")

    first = stream(Text, ['{"text":"\\', None, BadString(), '"\x7f', number, '"}\x7f'], asynchronous)
    second = stream(Text, ['\x7f{"text":', '"ok"}\x9f'], asynchronous)
    await anext(first)
    await anext(second)
    assert [v.text async for v in second][-1] == "ok"
    assert [v.text async for v in first][-1] == f'"\x7f{number}'
    assert [v async for v in stream(Text, ['{"text":"\\'], asynchronous)]
    await check_splits(Text, '\x7f{"text":"fresh"}\x9f', asynchronous, {"text": "fresh"})
