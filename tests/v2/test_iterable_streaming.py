from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Annotated, Any, Union, cast

import pytest
from hypothesis import example, given, strategies as st
from pydantic import AfterValidator, BaseModel, JsonValue, ValidationInfo, field_validator

from instructor.v2.core.errors import IncompleteOutputException
from instructor.v2.core.response_model import prepare_response_model
from instructor.v2.dsl.iterable import IterableBase, IterableModel, _TaskObjects
from tests.coverage._streams import async_items, collect_items, partition


class User(BaseModel):
    name: str
    bio: str


class Weather(BaseModel):
    location: str


class GoogleSearch(BaseModel):
    query: str


@given(st.text(max_size=64), st.text(max_size=64))
@example('\\"}{}', "a } b")
def test_get_object_preserves_the_suffix(first, second):
    a, b = (json.dumps({"bio": text}) for text in (first, second))
    assert IterableBase.get_object(f"{a},{b}", 0) == (a, b)


def test_iterable_scan_object_resumes_like_a_full_rescan() -> None:
    payload = '{"bio": "quote \\" } {"}, {"bio": "ends \\\\"}, {"x": {"y": "}"}, "z": [1, {"w": 2}]}, {"tail": "cut'
    from instructor.v2.dsl.iterable import _TaskObjects

    scanner = _TaskObjects(unwrap_tasks=False)
    buffer = ""
    objects = []
    for char in payload:
        buffer += char
        expected, buffer = IterableBase.get_object(buffer, 0)
        actual = [obj for obj, _ in scanner.feed(char)]
        assert actual == ([expected] if expected is not None else [])
        objects.extend(actual)

    assert objects == ['{"bio": "quote \\" } {"}', '{"bio": "ends \\\\"}', '{"x": {"y": "}"}, "z": [1, {"w": 2}]}']
    assert "".join(scanner.buffer) == buffer[buffer.index("{") :]


def test_iterable_pending_escape_survives_empty_chunk() -> None:
    scanner = _TaskObjects()
    prefix = '{"text":"\\'
    suffix = '"雪}[]"}'
    assert list(scanner.feed(prefix)) == []
    assert list(scanner.feed("")) == []
    assert list(scanner.feed(suffix + "{}")) == [(prefix + suffix, len(suffix)), ("{}", len(suffix) + 2)]
    scanner.finish()


USERS = IterableModel(User)
QUERY_TYPES = [Union[Weather, GoogleSearch], Weather | GoogleSearch]


@pytest.mark.parametrize("hint", QUERY_TYPES)
@given(st.text(), st.text())
def test_both_union_spellings_stream_in_order(hint, city, term):
    """2be59f17, 1454af92, cd698be4. Union spellings must agree on selection and unmatched payloads."""
    expected = [Weather(location=city), GoogleSearch(query=term)]
    chunks = ['{"tasks":[', expected[0].model_dump_json(), ",", expected[1].model_dump_json(), "]}"]
    for schema in (IterableModel(hint), prepare_response_model(Iterable[hint])):
        assert schema.__name__ == "IterableWeatherOrGoogleSearch"
        assert list(cast(Any, schema).tasks_from_chunks(chunks)) == expected
        with pytest.raises(ValueError, match="Failed to extract task type") as error:
            cast(Any, schema).extract_cls_task_type('{"private":"payload"}')
        assert "payload" not in str(error.value)


@given(
    st.text(alphabet='abc ]}[{"\\雪', max_size=25),
    st.lists(st.integers(0, 100), max_size=12),
    st.sampled_from(("", "]", ',{"name":"cut', '],"more":[')),
)
async def test_truncation_after_a_complete_item(asynchronous, bio, cuts, tail):
    expected = User(name="Alice", bio=bio)
    chunks = partition('{"tasks":[' + expected.model_dump_json() + tail, cuts)
    received = []
    with pytest.raises(IncompleteOutputException):
        if asynchronous:
            async for user in USERS.tasks_from_chunks_async(async_items(chunks), require_closed_list=True):
                received.append(user)
        else:
            received.extend(USERS.tasks_from_chunks(chunks, require_closed_list=True))
    assert received == [expected]


def test_inner_validator_errors_are_not_hidden_by_union_fallback():
    class Broken(BaseModel):
        name: str

        @field_validator("name")
        @classmethod
        def fail(cls, _):
            raise RuntimeError("validator failed")

    schema = IterableModel(Broken | User)
    with pytest.raises(RuntimeError, match="validator failed"):
        schema.extract_cls_task_type('{"name":"Sam","bio":"example"}')


# One task object; wrapper siblings must never add tasks.
A = '{"name":"a","bio":"x"}'


@pytest.mark.parametrize("split", [False, True], ids=["whole", "per-char"])
@pytest.mark.parametrize(
    ("payload", "names"),
    [
        (f'{{"tasks":[{A}],"meta":{{"name":"zz","bio":"y"}}}}', ["a"]),
        (f'{{"tasks":[{A}],"meta":[{{"name":"]}}","bio":"["}},{A}]}}', ["a"]),
        (f'{{"tasks":[{A}],"meta":{{"name":"zz"}}}}{{"name":"b","bio":"z"}}', ["a", "b"]),
        (f"[{A},{A}]", ["a", "a"]),
    ],
    ids=["sibling-object", "brackets-in-strings", "object-after-wrapper", "bare"],
)
def test_tasks_wrapper_sibling_keys_are_ignored(payload: str, names: list[str], split: bool) -> None:
    chunks = list(payload) if split else [payload]

    assert [user.name for user in USERS.tasks_from_chunks(chunks)] == names


@given(st.integers() | st.text())
def test_scalar_union_accepts_native_json(value):
    assert IterableModel(int | str).extract_cls_task_type(json.dumps(value)) == value


JSON = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text() | st.floats(allow_nan=False, allow_infinity=False),
    lambda children: st.lists(children, max_size=4) | st.dictionaries(st.text(), children, max_size=4),
    max_leaves=10,
)


@given(items=st.lists(JSON, max_size=8), cuts=st.lists(st.integers(0, 2000), max_size=20))
async def test_stream_agrees_with_validation_for_every_json_item_shape(asynchronous, items, cuts):
    model = IterableModel(JsonValue, name="JSON")
    document = json.dumps({"tasks": items, "metadata": [items]})
    chunks = partition(document, cuts)
    if asynchronous:
        result = [item async for item in model.tasks_from_chunks_async(async_items(chunks))]
    else:
        result = list(model.tasks_from_chunks(chunks))
    assert result == model.model_validate_json(document).tasks


@given(st.lists(st.dates(), max_size=8))
def test_native_scalar_tasks_are_never_dropped(dates):
    from datetime import date

    model = cast(Any, prepare_response_model(Iterable[date]))
    document = json.dumps({"tasks": [d.isoformat() for d in dates]})
    assert list(model.tasks_from_chunks(document, strict=True)) == dates
    with pytest.raises(IncompleteOutputException):
        list(model.tasks_from_chunks(['{"tasks":["2001-01-']))


@given(city=st.text(max_size=48), cutoff=st.integers(0, 8))
async def test_annotated_model_streams_apply_outer_validators_and_context(asynchronous, city, cutoff):
    """Annotated forwards attributes to its model. Calling that model skips the annotation."""

    def clip(record: Weather, info: ValidationInfo) -> Weather:
        assert info.context is not None
        return Weather(location=record.location[: info.context["cutoff"]])

    spec = Annotated[Weather, AfterValidator(clip)]
    data = [Weather(location=city).model_dump_json()]
    context = {"cutoff": cutoff}
    for schema in (IterableModel(spec), cast(Any, prepare_response_model(Iterable[spec]))):
        items = (
            schema.tasks_from_chunks_async(async_items(data), context=context)
            if asynchronous
            else schema.tasks_from_chunks(data, context=context)
        )
        assert await collect_items(items, asynchronous) == [Weather(location=city[:cutoff])]
