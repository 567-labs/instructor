"""Partial streaming must resolve fields that arrive under a validation alias.

The streamed JSON is keyed by the alias ``model_json_schema()`` advertises, while
``model.model_fields`` is keyed by the Python attribute name, so a name-only
lookup silently misses every aliased field.
"""

from __future__ import annotations

import pytest
from pydantic import AliasChoices, AliasPath, BaseModel, ConfigDict, Field

from tests.coverage._streams import partial_api


class Location(BaseModel):
    city: str
    lat: float


class Tag(BaseModel):
    name: str
    score: float


class PlainEnvelope(BaseModel):
    answer: str
    location: Location


class AliasedEnvelope(BaseModel):
    answer: str
    location: Location = Field(alias="loc")


class AliasedListEnvelope(BaseModel):
    title: str
    tags: list[Tag] = Field(alias="t")
    meta: Tag | None = Field(default=None, alias="m")


class ChoicesEnvelope(BaseModel):
    answer: str
    location: Location = Field(validation_alias=AliasChoices("loc", "location"))


class PathEnvelope(BaseModel):
    answer: str
    city: str = Field(validation_alias=AliasPath("payload", "city"))


def _last(model, chunk):
    return list(partial_api(model).model_from_chunks(iter([chunk])))[-1]


@pytest.mark.parametrize(
    "model,key",
    [(PlainEnvelope, "location"), (AliasedEnvelope, "loc"), (ChoicesEnvelope, "loc"), (ChoicesEnvelope, "location")],
)
def test_complete_nested_object_validates_before_its_envelope_closes(model, key):
    chunk = f'{{"answer":"hi","{key}":{{"city":"NYC","lat":1.5}},"tail":'
    assert _last(model, chunk).location == Location(city="NYC", lat=1.5)


def test_alias_list_and_optional_nested_are_models():
    chunk = '{"title":"x","t":[{"name":"a","score":1}],"m":{"name":"b","score":2},"z":'
    partial = _last(AliasedListEnvelope, chunk)
    assert partial.tags == [Tag(name="a", score=1)]
    assert partial.meta == Tag(name="b", score=2)


def test_missing_alias_path_stays_unset():
    partial = _last(PathEnvelope, '{"answer":"hi","other":1,"tail":')
    assert partial.answer == "hi" and partial.city is None


def test_shared_alias_paths_and_choice_order() -> None:
    class Shared(BaseModel):
        first: Tag = Field(validation_alias=AliasPath("items", 0))
        last: Tag = Field(validation_alias=AliasChoices(AliasPath("items", -1), "fallback"))

    chunk = '{"fallback":{"name":"unused","score":3},"items":[{"name":"a","score":1},{"name":"b","score":2}]'
    partial = _last(Shared, chunk)
    assert partial.first == Tag(name="a", score=1)
    assert partial.last == Tag(name="b", score=2)
    assert partial == Shared.model_validate_json(chunk + "}")


def test_nested_aliases_keep_extra_input() -> None:
    class WithExtras(BaseModel):
        model_config = ConfigDict(extra="allow")
        item: Tag = Field(validation_alias=AliasPath("payload", "item"))

    raw = '{"payload":{"item":{"name":"a","score":1}},"other":"kept"'
    partial = _last(WithExtras, raw)
    assert partial.item == Tag(name="a", score=1)
    assert partial.model_extra == {"other": "kept"}
