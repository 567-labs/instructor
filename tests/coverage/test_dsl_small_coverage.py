from __future__ import annotations

import typing

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel, ValidationError

import instructor.v2.dsl.simple_type as simple_type
from instructor.v2.dsl.citation import CitationMixin
from instructor.v2.dsl.json_tracker import JsonCompleteness, is_json_complete
from instructor.v2.dsl.maybe import Maybe
from instructor.v2.dsl.response_list import ListResponse, ResponseList
from instructor.v2.dsl.simple_type import ModelAdapter, is_simple_type, validateIsSubClass
from tests.v2._answers import User


class Claim(CitationMixin):
    fact: str


def test_citation_keeps_quotes_without_context_and_recovers_fuzzy_quotes() -> None:
    original = Claim.model_validate({"fact": "age", "substring_quotes": ["Jaxon is 20 years old"]})
    assert original.substring_quotes == ["Jaxon is 20 years old"]

    context = "Betty was a student. Jason is 20 years old."
    cited = Claim.model_validate(
        {"fact": "age", "substring_quotes": ["Jaxon is 20 years old", "not in the text"]}, context={"context": context}
    )
    assert cited.substring_quotes == ["Jason is 20 years old"]
    assert list(cited.get_spans(context)) == [(21, 42)]


def test_citation_keeps_quotes_when_validation_context_lacks_context_key() -> None:
    quotes = ["Jaxon is 20 years old"]

    cited = Claim.model_validate({"fact": "age", "substring_quotes": quotes}, context={"request_id": "req_123"})

    assert cited.substring_quotes == quotes


@pytest.mark.parametrize(
    ("value", "complete"), [("", False), ("  \n\t", False), ('{"ok": true}', True), ('{"ok":', False)]
)
def test_is_json_complete_handles_empty_complete_and_partial_values(value: str, complete: bool) -> None:
    assert is_json_complete(value) is complete


def test_json_tracker_marks_every_nested_path_and_returns_a_copy() -> None:
    tracker = JsonCompleteness()
    tracker.analyze('{"user": {"name": "Ada"}, "items": [{"id": 1}, 2]}')

    expected = {"", "user", "user.name", "items", "items[0]", "items[0].id", "items[1]"}
    assert tracker.is_root_complete()
    assert tracker.get_complete_paths() == expected
    assert all(tracker.is_path_complete(path) for path in expected)

    returned = tracker.get_complete_paths()
    returned.clear()
    assert tracker.get_complete_paths() == expected

    tracker.analyze(" \n ")
    assert not tracker.is_root_complete()
    assert tracker.get_complete_paths() == set()


def test_json_tracker_uses_siblings_for_partial_lists_and_objects() -> None:
    tracker = JsonCompleteness()
    tracker.analyze('{"done": true, "items": [{"name": "A"}, {"name": "B", "unfinished": "hel')

    assert tracker.get_complete_paths() == {"done", "items[0]", "items[0].name", "items[1].name"}
    assert not tracker.is_root_complete()
    assert not tracker.is_path_complete("items")
    assert not tracker.is_path_complete("items[1]")
    assert not tracker.is_path_complete("items[1].unfinished")

    tracker.analyze("}")
    assert tracker.get_complete_paths() == set()


@given(st.text(), st.text(), st.booleans())
def test_maybe_model_validates_results_defaults_and_truthiness(name, message, error):
    """824a7b53, 3f10d812, 55415d36. The corrected singular result key controls truthiness."""
    maybe_user = Maybe(User)
    assert maybe_user.__name__ == "MaybeUser" and Maybe(User) is not maybe_user
    assert set(maybe_user.model_fields) == {"error", "message", "result"}
    assert maybe_user.model_fields["result"].description.startswith("Correctly extracted result")
    present = maybe_user.model_validate({"result": {"name": name}})
    assert present and present.result == User(name=name) and present.message is None and present.error is False
    absent = maybe_user.model_validate({"message": message, "error": error})
    assert not absent and absent.result is None and absent.error is error and absent.message == message

    with pytest.raises(ValidationError):
        maybe_user.model_validate({"result": {"name": 123}})


def test_response_list_preserves_raw_response_on_slices_and_alias() -> None:
    raw_response = {"provider": "test", "request_id": "req-1"}
    values = ListResponse.from_list([1, 2, 3], raw_response=raw_response)

    assert ResponseList is ListResponse
    assert values.get_raw_response() is raw_response
    assert values[1] == 2
    assert isinstance(values[1:], ListResponse)
    assert values[1:] == [2, 3]
    assert values[1:].get_raw_response() is raw_response
    assert ListResponse().get_raw_response() is None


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

    monkeypatch.setattr(simple_type, "hasattr", lambda *_: False, raising=False)
    assert is_simple_type(simple_iterable)
    assert not is_simple_type(literal_iterable)
    assert not is_simple_type(bare_iterable)
