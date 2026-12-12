"""A legacy business record can have fields named model and raw (#2830)."""

import json
from types import SimpleNamespace

import pytest
from hypothesis import example, given, strategies as st
from pydantic import BaseModel, RootModel, ValidationError, field_validator

from instructor.cache import AutoCache, load_cached_response, store_cached_response


class Device(BaseModel):
    model: str
    year: int


class Solo(BaseModel):
    model: str


class Widget(BaseModel):
    model: str
    raw: str


@given(st.one_of(st.text().map(json.dumps), st.integers().map(str), st.just("null")), st.booleans())
@example("ThinkPad", True)
@example('{"sku": 1}', False)
def test_field_names_alone_cannot_identify_a_legacy_envelope(name, strict):
    """3d6ff42b. Scalar JSON or a missing inner field must not consume a business record."""
    cache = AutoCache()
    for model in (Device(model=name, year=2026), Solo(model=name), Widget(model=name, raw="data")):
        cache.set("record", model.model_dump_json())
        assert load_cached_response(cache, "record", type(model), strict=strict) == model


@pytest.mark.parametrize("item", [Device(model="abc", year=2026), RootModel[int](123), RootModel[list[int]]([1, 2])])
def test_untagged_and_tagged_envelopes_restore_with_or_without_raw(item):
    cache = AutoCache()
    cache.set("old", json.dumps({"model": item.model_dump_json()}))
    restored = load_cached_response(cache, "old", type(item), strict=True)
    assert restored == item and not hasattr(restored, "_raw_response")

    item = item.model_copy()
    object.__setattr__(item, "_raw_response", {"id": "resp-1"})
    store_cached_response(cache, "tagged", item)
    restored = load_cached_response(cache, "tagged", type(item), strict=True)
    assert restored == item
    assert vars(restored)["_raw_response"] == SimpleNamespace(id="resp-1")


def test_rejected_envelope_cannot_be_reinterpreted_as_business_fields() -> None:
    class Restricted(BaseModel):
        model: str

        @field_validator("model")
        @classmethod
        def check_model(cls, value: str) -> str:
            if value == "blocked":
                raise ValueError("blocked model")
            return value

    cache = AutoCache()
    cache.set("restricted", json.dumps({"model": '{"model":"blocked"}', "raw": None}))
    with pytest.raises(ValidationError, match="blocked model"):
        load_cached_response(cache, "restricted", Restricted)


def test_invalid_cache_document_reports_json_error() -> None:
    cache = AutoCache()
    cache.set("broken", "incomplete{")
    with pytest.raises(ValidationError) as caught:
        load_cached_response(cache, "broken", Device)
    assert caught.value.errors()[0]["type"] == "json_invalid"


def test_invalid_inner_and_outer_documents_report_inner_error() -> None:
    cache = AutoCache()
    cache.set("broken", json.dumps({"model": '{"year":2026}', "raw": None}))
    with pytest.raises(ValidationError) as caught:
        load_cached_response(cache, "broken", Device)
    assert [error["loc"] for error in caught.value.errors()] == [("model",)]
