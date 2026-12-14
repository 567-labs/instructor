"""Cached responses must reload into the model that produced them."""

from __future__ import annotations

import json

import pytest
from hypothesis import given, strategies as st
from pydantic import AliasPath, BaseModel, Field, ValidationError

from instructor.cache import AutoCache, load_cached_response, store_cached_response


class Address(BaseModel):
    postal_code: str = Field(alias="postalCode")


class Person(BaseModel):
    user_id: int = Field(alias="userId")
    full_name: str = Field(alias="fullName")
    address: Address


@given(st.integers(), st.text(), st.text(), st.booleans())
def test_nested_aliases_restore_from_wire_and_field_names(number, name, postcode, strict):
    """3e994d07. Both the old wire representation and the tagged response restore nested aliases."""
    original = Person(userId=number, fullName=name, address=Address(postalCode=postcode))
    cache = AutoCache()
    cache.set("alias", original.model_dump_json(by_alias=True))
    store_cached_response(cache, "names", original)
    for key in ("alias", "names"):
        assert load_cached_response(cache, key, Person, context={"unused": True}, strict=strict) == original


def test_separate_validation_and_serialization_aliases_round_trip():
    class Child(BaseModel):
        code: int = Field(validation_alias=AliasPath("ids", 0), serialization_alias="outputCode")

    class Envelope(BaseModel):
        children: list[Child] = Field(alias="items")

    model = Envelope.model_validate({"items": [{"ids": [9]}]})
    cache = AutoCache()
    store_cached_response(cache, "entry", model)
    assert load_cached_response(cache, "entry", Envelope, strict=True) == model
    cache.set("entry", '{"children":[{"code":"9"}]}')
    with pytest.raises(ValidationError):
        load_cached_response(cache, "entry", Envelope, strict=True)
    assert load_cached_response(cache, "entry", Envelope, strict=False) == model


def test_schema_fallback_preserves_field_names_and_original_configuration(monkeypatch):
    from instructor.v2.core import cache_response

    class OldEntry(BaseModel):
        code: int = Field(alias="wireCode")
        values: list[int] = Field(default_factory=list)

    monkeypatch.setattr(cache_response, "_SUPPORTS_BY_NAME", False)
    cache = AutoCache()
    cache.set("legacy", '{"code":1,"values":[1,2]}')
    expected = OldEntry(wireCode=1, values=[1, 2])
    for _ in range(2):
        assert load_cached_response(cache, "legacy", OldEntry) == expected
    # Changing an alias during rebuild must also replace the fallback validator.
    OldEntry.model_fields["code"].validation_alias = "newCode"
    OldEntry.model_rebuild(force=True)
    cache.set("legacy", '{"newCode":1,"values":[1,2]}')
    assert load_cached_response(cache, "legacy", OldEntry) == expected
    with pytest.raises(ValidationError):
        OldEntry.model_validate({"code": 1})


def test_cache_keeps_overlapping_field_names_distinct() -> None:
    class Pair(BaseModel):
        a: int = Field(validation_alias="b")
        b: int = Field(validation_alias="c")

    class Nested(BaseModel):
        pair: Pair

    original = Nested.model_validate({"pair": {"b": 1, "c": 2}})
    cache = AutoCache()
    store_cached_response(cache, "pair", original)
    assert load_cached_response(cache, "pair", Nested, strict=True) == original

    # Previous Instructor versions wrote the same field-name JSON without a tag.
    cache.set("pair", json.dumps({"model": original.model_dump_json(), "raw": None}))
    assert load_cached_response(cache, "pair", Nested, strict=True) == original

    # Raw, alias-keyed records use the original wire representation.
    cache.set("pair", '{"pair":{"b":1,"c":2}}')
    assert load_cached_response(cache, "pair", Nested, strict=True) == original
