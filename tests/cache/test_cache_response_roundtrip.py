import json
from typing import cast

import pytest
from pydantic import BaseModel, ConfigDict, Json, computed_field
from typing_extensions import NotRequired, TypedDict

from instructor.cache import AutoCache, load_cached_response, store_cached_response
from instructor.processing.response import handle_response_model
from tests._models import Answer


class JsonAnswer(BaseModel):
    values: Json[list[int]]


class NestedAnswer(BaseModel):
    answers: list[JsonAnswer]


class ComputedAnswer(Answer):
    model_config = ConfigDict(extra="forbid")

    @computed_field
    @property
    def doubled(self) -> int:
        return self.value * 2


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    "original",
    [
        pytest.param(JsonAnswer.model_validate({"values": "[1, 2, 3]"}), id="json-field"),
        pytest.param(NestedAnswer.model_validate({"answers": [{"values": "[1, 2, 3]"}]}), id="nested-json-field"),
        pytest.param(ComputedAnswer(value=3), id="computed-field-forbid-extra"),
        pytest.param(Answer(value=3), id="plain-model"),
    ],
)
def test_cached_response_round_trips(original: BaseModel, strict: bool) -> None:
    cache = AutoCache()
    store_cached_response(cache, "answer", original)
    restored = load_cached_response(cache, "answer", type(original), strict=strict)
    assert type(restored) is type(original)
    assert restored == original
    assert restored.model_dump() == original.model_dump()


class Record(TypedDict):
    _id: str
    _note: NotRequired[str]


@pytest.mark.parametrize("record", [{"_id": "document-1"}, {"_id": "document-1", "_note": "saved"}])
@pytest.mark.parametrize("response", [Record, list[Record]], ids=["single", "nested"])
def test_cached_typed_dict_preserves_underscore_keys_and_omission(response, record):
    model, _ = handle_response_model(response)
    assert isinstance(model, type) and issubclass(model, BaseModel)
    data = record if response is Record else {"tasks": [record]}
    original = model.model_validate(data)
    cache = AutoCache()
    store_cached_response(cache, "record", original)
    restored = load_cached_response(cache, "record", type(original))
    assert restored == original
    assert restored.model_dump(by_alias=True, exclude_unset=True) == data


def test_legacy_nested_typed_dict_envelope_retains_wire_keys() -> None:
    class Record(TypedDict):
        _id: str

    model, _ = handle_response_model(list[Record])
    response_type = cast(type[BaseModel], model)
    original = response_type.model_validate({"tasks": [{"_id": "document-1"}]})
    cache = AutoCache()
    cache.set("prior-typed-dict", json.dumps({"model": original.model_dump_json(round_trip=True), "raw": None}))
    assert load_cached_response(cache, "prior-typed-dict", response_type) == original
