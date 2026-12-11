from __future__ import annotations

import typing

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel, ValidationError

from instructor.v2.dsl.maybe import Maybe
from instructor.v2.dsl.simple_type import ModelAdapter, is_simple_type, validateIsSubClass
from tests.v2._answers import User


@given(st.text(), st.text(), st.booleans())
def test_maybe_model_validates_results_defaults_and_truthiness(name, message, error):
    """824a7b53, 3f10d812, 55415d36. The corrected singular result key controls truthiness."""
    maybe_user = Maybe(User)
    assert maybe_user.__name__ == "MaybeUser" and Maybe(User) is not maybe_user
    assert set(maybe_user.model_fields) == {"error", "message", "result"}
    description = maybe_user.model_fields["result"].description
    assert description and description.startswith("Correctly extracted result")
    present = maybe_user.model_validate({"result": {"name": name}})
    assert present and present.result == User(name=name) and present.message is None and present.error is False
    absent = maybe_user.model_validate({"message": message, "error": error})
    assert not absent and absent.result is None and absent.error is error and absent.message == message

    with pytest.raises(ValidationError):
        maybe_user.model_validate({"result": {"name": 123}})


def test_model_adapter_accepts_simple_values_and_rejects_models() -> None:
    adapted = typing.cast(type[BaseModel], ModelAdapter[int])
    assert adapted.model_validate({"content": 7}).model_dump() == {"content": 7}
    assert adapted.model_json_schema()["properties"]["content"]["type"] == "integer"

    with pytest.raises(AssertionError, match="Only simple types are supported"):
        ModelAdapter[User]


@given(st.lists(st.sampled_from([list, set, frozenset, tuple]), min_size=1, max_size=4))
def test_validate_is_subclass_distinguishes_models_from_generic_annotations(containers):
    """795c3cf3, 8841b5a2. Neither a generic alias nor Any is a concrete model class."""
    hint = typing.cast(typing.Any, User)
    for container in containers:
        hint = container[hint]
        assert not validateIsSubClass(hint)
    assert not validateIsSubClass(typing.Any)
    assert validateIsSubClass(User)
    assert not validateIsSubClass(list[User])
    assert not validateIsSubClass(typing.List[User])  # noqa: UP006


def test_is_simple_type_handles_legacy_iterable_origins(monkeypatch: pytest.MonkeyPatch) -> None:
    original_get_origin = typing.get_origin
    union_iterable = typing.Iterable[typing.Union[int, str]]
    simple_iterable = typing.Iterable[int]
    literal_iterable = typing.Iterable[typing.Literal["one"]]
    bare_iterable = typing.Iterable

    def legacy_get_origin(value: object) -> object:
        if value in {union_iterable, simple_iterable, literal_iterable, bare_iterable}:
            return typing.Iterable
        return original_get_origin(value)

    monkeypatch.setattr(typing, "get_origin", legacy_get_origin)
    assert is_simple_type(union_iterable)
    assert is_simple_type(simple_iterable)

    assert not is_simple_type(literal_iterable)
    assert not is_simple_type(bare_iterable)
