"""Distinguish a content envelope from a list of structured tasks."""

import typing
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum
from functools import reduce
from operator import or_
from typing import Annotated, Any, Literal, NewType
from uuid import UUID

import pytest
from hypothesis import given, settings, strategies as st
from pydantic import BaseModel, Field, ValidationError
from pydantic_core import core_schema, to_jsonable_python
from typing_extensions import NotRequired, TypeAliasType, TypedDict

from instructor.dsl import Partial, is_simple_type
from instructor.v2.core.response_model import is_typed_dict, prepare_response_model
from instructor.v2.dsl.iterable import IterableBase


class A(BaseModel):
    x: int


class B(BaseModel):
    y: str


class C(BaseModel):
    z: float


class Color(Enum):
    RED = "red"


@dataclass(frozen=True, slots=True)
class Point:
    x: int


class Custom:
    @classmethod
    def __get_pydantic_core_schema__(cls, *args):
        return core_schema.no_info_plain_validator_function(str)


class Unsupported:
    pass


class NotTyped(dict):
    name: str


@given(st.integers(-100, 100))
def test_iterable_members_can_supply_their_own_pydantic_schema(n):
    model: Any = prepare_response_model(Iterable[Custom])
    item = {"n": n}
    assert model.model_validate({"tasks": [item]}).tasks == [str(item)]
    assert list(model.tasks_from_chunks(['{"tasks":[{"n":', str(n), "}]}"])) == [str(item)]


def test_invalid_iterable_member():
    assert not is_typed_dict(NotTyped)
    with pytest.raises(TypeError, match="iterable elements must have a Pydantic"):
        prepare_response_model(list[Unsupported])


NATIVE_TYPES = (Color, date, Decimal, UUID, Point)


@pytest.mark.parametrize(
    "hint",
    [
        str,
        int,
        float,
        bool,
        *NATIVE_TYPES,
        Annotated[int, Field(gt=0)],
        Literal[1, 2],
        int | str,
        dict[str, int],
        set[int],
        tuple[int, str],
        *(list[t] for t in (*NATIVE_TYPES, Custom, object)),
        list[Annotated[A, Field()]],
        list[Literal["yes"]],
        list[int | str],
        typing.List[typing.Union[int, str]],  # noqa: UP006
        typing.List,  # noqa: UP006
    ],
)
def test_content(hint):
    assert is_simple_type(hint)
    assert "content" in prepare_response_model(hint).model_fields


@pytest.mark.parametrize(
    "hint",
    [
        A,
        Partial[A],
        Iterable[int],
        list[A],
        typing.List[A],  # noqa: UP006
        list[Unsupported],
        list[None],
        list.__class_getitem__("ForwardRef"),
    ],
)
def test_other_shapes(hint):
    assert not is_simple_type(hint)


@given(st.permutations([A, B, C]), st.integers(2, 3), st.booleans())
def test_structured_union_names_follow_member_order(members, count, traditional):
    chosen = tuple(members[:count])
    hint: Any = typing.Union[chosen] if traditional else reduce(or_, chosen)
    schema = prepare_response_model(list[hint])
    names = [m.__name__ for m in chosen]
    assert issubclass(schema, IterableBase)
    assert schema.__name__ == "Iterable" + "Or".join(names)
    wire = schema.model_json_schema()
    assert set(wire["$defs"]) == set(names)
    assert set(wire["properties"]) == {"tasks"}


@given(st.lists(st.integers(), max_size=8))
def test_nested_generics(values):
    """a3137a76, b53afabf. Preserve nested values across collection and union annotations."""
    for hint, payload in [
        (list[list[int]], [values]),
        (list[dict[str, int]], [{"v": v} for v in values]),
        (list[tuple[int, str]], [(v, "item") for v in values]),
        (list[list[int] | str], [values, "end"]),
    ]:
        model = prepare_response_model(hint)
        assert model.model_json_schema()["properties"]["content"]["type"] == "array"
        assert model.model_validate({"content": payload}).model_dump()["content"] == payload


class Std(typing.TypedDict):
    n: int


class Backport(TypedDict):
    n: int


@pytest.mark.parametrize("row", [Std, Backport])
@given(st.integers())
def test_typed_dict_lists_use_the_structured_schema(row, n):
    form = list[row]
    assert not is_simple_type(form)
    model: Any = prepare_response_model(form)
    assert model is prepare_response_model(form)
    assert model.model_validate({"tasks": [{"n": n}]}).tasks[0]["n"] == n


Positive = TypeAliasType("Positive", Annotated[int, Field(gt=0)])
UserId = NewType("UserId", int)
Native = getattr(typing, "TypeAliasType", TypeAliasType)("Native", Annotated[int, Field(gt=0)])


@given(st.integers(min_value=1))
def test_named_types_preserve_constraints(n):
    for hint in (UserId, Positive, Native):
        assert prepare_response_model(hint).model_validate({"content": n}).model_dump() == {"content": n}
    for item in (Positive, Native):
        with pytest.raises(ValidationError):
            prepare_response_model(list[item]).model_validate({"content": [-n]})


K = typing.TypeVar("K")
V = typing.TypeVar("V")


@dataclass(frozen=True, slots=True)
class Match(typing.Generic[V]):
    value: V
    score: Annotated[int, Field(ge=0, le=100)]


@given(st.integers(0, 100), st.text(max_size=20))
def test_nullable_generic_records_keep_their_parameter_and_validation(score, value):
    model: Any = prepare_response_model(Match[str] | None)
    assert model is prepare_response_model(Match[str] | None)
    assert model is not prepare_response_model(Match[int] | None)
    assert model(content=None).content is None
    assert model(content={"value": value, "score": score}).content == Match(value, score)
    with pytest.raises(ValidationError):
        model(content={"value": value, "score": score + 101})


class Row(TypedDict, typing.Generic[K, V]):
    key: K
    reversed: tuple[V, K]
    metadata: NotRequired[dict[str, list[V]]]
    note: str


@given(key=st.integers(), value=st.text(), extras=st.booleans())
def test_typed_dict_generic_parameters_bind_in_field_order(key, value, extras):
    hint = Row[int, str]
    assert is_typed_dict(hint)
    assert not is_simple_type(list[hint])
    data = {"key": key, "reversed": (value, key), "note": "test"}
    if extras:
        data["metadata"] = {"items": [value]}
    model: Any = prepare_response_model(hint)
    assert model is prepare_response_model(hint)
    assert model is not prepare_response_model(Row[str, int])
    results: Any = prepare_response_model(Iterable[hint])
    result = results.model_validate({"tasks": [data]}, strict=True).tasks[0]
    assert result.model_dump(round_trip=True) == data
    assert ("metadata" in result) == extras
    with pytest.raises(ValidationError):
        model.model_validate({**data, "key": value}, strict=True)


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize(
    "hint,record", [(A | None, A), (A | None, None), (Point | None, Point), (Point | None, None), (Point, Point)]
)
@settings(max_examples=32)
@given(data=st.data())
async def test_nullable_records_and_frozen_dataclasses_keep_their_native_type(
    asynchronous, provider, hint, record, data
):
    """A null value is a validated result. The raw completion is still available."""
    from instructor import AsyncInstructor, Instructor, Mode, Provider
    from instructor.cache import AutoCache
    from instructor.v2.core.patch import patch_v2
    from tests.coverage._streams import mock_call, resolve, tool_name
    from tests.v2._answers import sdk_response

    expected = record(x=data.draw(st.integers(-1000, 1000))) if record is not None else None
    content = to_jsonable_python(expected)
    sdk = Provider(provider)

    def reply(**kwargs):
        assert "_raw_completion" not in kwargs
        return sdk_response(sdk, [(tool_name(sdk, kwargs), {"content": content})])

    send = mock_call(asynchronous, spec_set=[], side_effect=reply)
    client = (AsyncInstructor if asynchronous else Instructor)(None, patch_v2(send, sdk, Mode.TOOLS), provider=sdk)
    calls = []
    client.on("completion:response", calls.append)
    cache = AutoCache()
    for _ in range(2):
        result, raw = await resolve(client.create_with_completion([], hint, cache=cache), asynchronous)
        assert len(calls) == 1
        assert raw.id == calls[0].id
        assert type(result) is type(expected)
        assert result == expected
