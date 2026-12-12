import json
from typing import Any, Literal

import pytest
from hypothesis import example, given, strategies as st
from pydantic import AliasChoices, AliasPath, BaseModel, Field, model_validator

from instructor.v2.dsl.json_tracker import JsonCompleteness
from tests.coverage._streams import partial_api, stream


class Reading(BaseModel):
    number: int = Field(alias="n")


class Readings(BaseModel):
    featured: Reading = Field(validation_alias=AliasChoices("lead", "lead.value"))
    selected: Reading | None = Field(default=None, validation_alias=AliasPath("payload", "rows", -1))
    items: list[Reading] = Field(alias="entries[0]")
    mapping: dict[str, Reading] = Field(alias="map.values")


class CollidingPaths(BaseModel):
    dotted: Reading = Field(validation_alias=AliasPath("node", "sample"))
    bracketed: Reading = Field(validation_alias=AliasPath("rows", 0))


class MutatingPayload(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def add_reading(cls, data: dict[str, Any]) -> dict[str, Any]:
        data["new"] = {"n": "9"}
        return data


class ValidatorInput(BaseModel):
    payload: MutatingPayload
    selected: Reading = Field(validation_alias=AliasPath("payload", "new"))


def readings_snapshot(featured, selected=None, items=None, mapping=None):
    return {
        "featured": {"number": featured},
        "selected": {"number": selected} if selected is not None else None,
        "items": [{"number": item} for item in items] if items is not None else None,
        "mapping": ({key: {"number": item} for key, item in mapping.items()} if mapping is not None else None),
    }


@pytest.mark.parametrize(
    ("model", "chunks", "expected"),
    [
        pytest.param(
            Readings,
            [
                '{"lead.value":{"n":"1',
                '"},"payload":{"rows":[{"n":"2"}',
                ',{"n":"3"}]},"entries[0]":[{"n":"4"}',
                ',{"n":"5"}],"map.values":{"some.key":{"n":"6"}',
                ',"other[0]":{"n":"7"}',
                '},"lead":{"n":"8"}}',
            ],
            [
                readings_snapshot("1"),
                readings_snapshot(1, "2"),
                readings_snapshot(1, 3, ["4"]),
                readings_snapshot(1, 3, [4, 5], {"some.key": "6"}),
                readings_snapshot(1, 3, [4, 5], {"some.key": 6, "other[0]": "7"}),
                readings_snapshot(8, 3, [4, 5], {"some.key": 6, "other[0]": 7}),
            ],
            id="nested-aliases",
        ),
        pytest.param(
            CollidingPaths,
            ['{"node.sample":0,"rows[0]":0,"node":{"sample":{"n":"8', '"}},"rows":[{"n":"9"}', "]}"],
            [
                {"dotted": {"number": 8}, "bracketed": {"number": None}},
                {"dotted": {"number": 8}, "bracketed": {"number": 9}},
                {"dotted": {"number": 8}, "bracketed": {"number": 9}},
            ],
            id="flattened-path-collisions",
        ),
        pytest.param(
            ValidatorInput,
            ['{"payload":{"existing":0},"still_open":"x'],
            [{"payload": {}, "selected": {"number": "9"}}],
            id="validator-mutates-completed-input",
        ),
    ],
)
async def test_partial_stream_preserves_each_snapshot(model, chunks, expected, asynchronous):
    assert [item.model_dump(warnings=False) async for item in stream(model, chunks, asynchronous)] == expected


@pytest.mark.parametrize(
    ("document", "expected", "absent"),
    [
        ("}", set(), {""}),
        (
            '{"done":true,"items":[{"name":"A"},{"name":"B","unfinished":"hel',
            {"done", "items[0]", "items[0].name", "items[1].name"},
            {"items", "items[1]", "items[1].unfinished"},
        ),
        (
            '{"user":{"name":"Ada"},"items":[{"id":1},2]}',
            {"", "user", "user.name", "items", "items[0]", "items[0].id", "items[1]"},
            {"missing"},
        ),
        (
            '{"done":{"values":[{"x":1},false]},"open":{"next":[0,',
            {"done", "done.values", "done.values[0]", "done.values[0].x", "done.values[1]"},
            {"", "done.missing", "done.values[0].missing", "done.values[2]", "open"},
        ),
        (
            '{"node.sample":{"n":1},"rows[0]":{"n":2},"node":{"sample":',
            {"node.sample", "node.sample.n", "rows[0]", "rows[0].n"},
            {"", "node", "node.sample.missing", "rows"},
        ),
        (
            '{"node":{"sample":{"n":1}},"rows":[{"n":2}],"node.sample":{"n":3',
            {"node", "node.sample", "node.sample.n", "rows", "rows[0]", "rows[0].n"},
            {"", "node.sample.missing", "rows[1]"},
        ),
        ('{"":{"n":1},"next":0,"open":"abc', {"", "n", "next"}, {"open", ".n", "missing"}),
        (
            '{"node":{"":{"value":1},"last":0},"open":"abc',
            {"node", "node.", "node..value", "node.last"},
            {"", "node.value", "node.missing", "open"},
        ),
        ('[{"a.b":{"[0]":true}},{', {"[0]", "[0].a.b", "[0].a.b.[0]"}, {"", "[0].a", "[0].a.b[0]", "[1]"}),
        (
            '{"node":{"empty":{},"zero":0},"list":[]}',
            {"", "list", "node", "node.empty", "node.zero"},
            {"node.empty.missing", "node.zero.missing", "list[0]"},
        ),
    ],
)
def test_tracker_keeps_exact_flattened_paths(document: str, expected: set[str], absent: set[str]) -> None:
    tracker = JsonCompleteness()
    tracker.analyze(document)
    from instructor.v2.dsl.json_tracker import is_json_complete

    assert is_json_complete(document) == tracker.document_complete
    assert tracker.is_root_complete() == ("" in expected)
    assert all(tracker.is_path_complete(path) for path in expected)
    assert not any(tracker.is_path_complete(path) for path in absent)
    returned = tracker.get_complete_paths()
    assert returned == expected
    returned.clear()
    assert tracker.get_complete_paths() == expected

    tracker.analyze(" ")
    assert not is_json_complete("") and not is_json_complete(" ")
    assert not tracker.is_root_complete()
    assert tracker.get_complete_paths() == set()


class Status(BaseModel):
    label: Literal["ready"]


@given(st.text(alphabet="az.[]09", min_size=1, max_size=5), st.booleans(), st.integers(1, 4))
def test_a_literal_key_and_an_alias_path_can_share_a_spelling(key: str, reverse: bool, cut: int) -> None:
    """536d7686, 99f3de1b, c9563bc3. An earlier valid sibling cannot invalidate an open label."""

    class Pair(BaseModel):
        literal: Status = Field(alias=f"{key}.child")
        nested: Status = Field(validation_alias=AliasPath(key, "child"))

    value = {"label": "ready"}
    rows = [(key, {"child": value}), (f"{key}.child", value)]
    data = dict(reversed(rows) if reverse else rows)
    document = json.dumps(data)
    split = document.rindex("ready") + cut
    tracker = JsonCompleteness()
    tracker.analyze(document[:split])
    assert tracker.is_path_complete(f"{key}.child")
    assert tracker.is_path_complete((f"{key}.child",)) is reverse
    assert tracker.is_path_complete((key, "child")) is not reverse
    assert not tracker.is_path_complete(())
    first, last = list(partial_api(Pair).model_from_chunks([document[:split], document[split:]]))
    assert (first.nested if reverse else first.literal).label == "ready"[:cut]
    assert (first.literal if reverse else first.nested).label == "ready"
    assert type(last) is Pair
    assert last == Pair.model_validate(data)


@given(st.integers(1, 16), st.text(max_size=32), st.text(max_size=32))
@example(1, "", "")
def test_exact_locations_distinguish_root_and_empty_keys_and_normalize_indices(size, key, value):
    tracker = JsonCompleteness()
    array = key + "x"
    document = json.dumps({"": True, key: value, array: list(range(size))})
    for complete in (False, True):
        tracker.analyze(document if complete else document[:-2])
        tracker.get_complete_paths()
        assert tracker.document_complete is complete
        assert tracker.is_path_complete(("",))
        assert tracker.is_path_complete(()) is complete
        for index in range(size):
            expected = complete or index < size - 1
            assert tracker.is_path_complete((array, index)) is expected
            assert tracker.is_path_complete((array, index - size)) is expected
        assert not tracker.is_path_complete((array, size))
        assert not tracker.is_path_complete((array, "0"))
    for unfinished in (document[:-1], ""):
        tracker.analyze(unfinished)
        tracker.get_complete_paths()
        assert not tracker.document_complete


class Counters(BaseModel):
    queued: int
    done: int


@given(st.integers(0, 9999), st.text(max_size=16))
def test_plain_snapshot_has_model_construct_semantics(n: int, extra: str) -> None:
    prefix = json.dumps({"extra": extra, "queued": str(n)})[:-1]
    first, second, final = partial_api(Counters).model_from_chunks([prefix, ',"done":"1"', "}"])
    assert first == Counters.model_construct(queued=str(n), done=None)
    assert first.model_fields_set == {"queued", "done"}
    assert first.model_extra is None
    first.queued = -1
    assert second.queued == str(n)
    assert final == Counters(queued=n, done=1)


class Caption(BaseModel):
    language: str
    text: str


@given(
    st.text(max_size=28),
    st.booleans(),
    st.integers(1, 8),
    st.sampled_from(["", ' "text":"old",', ' "meta":{"text":"nested"},']),
)
@example('a"b\\c', False, 1, "")
@example("a\nb😀c", True, 2, "")
@example("雪👻", True, 1, "")
def test_text_continuations_equal_full_redecoding_at_every_boundary(text, ascii_only, width, prefix):
    """No snapshot may depend on a previous consumer mutation or skip a split escape."""
    from jiter import from_json

    literal = json.dumps(text, ensure_ascii=ascii_only)
    body = "{" + prefix + '"language":"en","text":' + literal + "}"
    chunks = [body[i : i + width] for i in range(0, len(body), width)]
    stream = partial_api(Caption).model_from_chunks(chunks)
    offset = 0
    for chunk, item in zip(chunks, stream, strict=True):
        offset += len(chunk)
        data = from_json(body[:offset].encode(), partial_mode="trailing-strings")
        assert (item.language, item.text) == (data.get("language"), data.get("text"))
        assert item.model_fields_set == {"text", "language"}
        item.text = "edited"
        item.model_fields_set.clear()


def test_tool_switch_discards_an_open_text_continuation():
    from instructor.v2.dsl.iterable import _ToolCallStart

    parts = ['{"text":"', "pending", _ToolCallStart('{"language":"en","text":"'), "next", '"}']
    models = partial_api(Caption).model_from_chunks(parts)
    assert [m.text for m in models] == ["", "pending", "", "next", "next"]
