"""A wire key can also be a Python keyword, model method or synthesized field name."""

import json
from typing import Any, cast

import pytest
from hypothesis import example, given, settings, strategies as st
from pydantic import ValidationError
from typing_extensions import NotRequired, ReadOnly, TypedDict

from instructor import Mode, ResponseSchema
from instructor.cache import AutoCache
from instructor.processing.response import handle_response_model, process_response
from instructor.v2.core.cache_response import load_cached_response, store_cached_response
from tests.coverage._openai import chat_completion, tool_call

keys = st.sampled_from(["", "get", "class", "a/b", "🐍", "_id", "field_id", "field_id_", *dir(ResponseSchema)])


@given(st.lists(keys, min_size=1, max_size=16, unique=True))
@example(["_id", "field_id", "field_id_", "_", "__", "field_", "field__"])
@example(["model_dump", "fieldmodel_dump", "fieldmodel_dump_", "field_model_dump", "_model_dump"])
@example(["model_validate", "model_config", "model_fields", "schema", "dict", "openai_schema", "parse_json"])
def test_wire_keys_survive_validation_and_synthetic_name_collisions(names):
    """dcf9b4fc. Alias allocation must remain injective even when other keys look like aliases."""
    schema = cast(Any, TypedDict)("Record", dict.fromkeys(names, str))
    model, request = handle_response_model(schema, mode=Mode.TOOLS)
    tool = request["tools"][0]["function"]["parameters"]
    assert set(tool["properties"]) == set(tool["required"]) == set(names)
    payload = {key: str(i) for i, key in enumerate(names)}
    response = chat_completion(tool_calls=[tool_call("Record", payload)])
    value = process_response(response, response_model=model, mode=Mode.TOOLS, stream=False)
    assert all(k in value and value[k] == v for k, v in payload.items())
    assert json.loads(value.model_dump_json(by_alias=True)) == payload
    serialized = value.model_dump_json(round_trip=True)
    assert json.loads(serialized) == payload
    assert type(value).model_validate_json(serialized).model_dump(by_alias=True) == payload
    del payload[names[0]]
    with pytest.raises(ValidationError):
        type(value).model_validate(payload)


@given(st.lists(keys, min_size=2, max_size=2, unique=True), st.integers(-1000, 1000))
@example(["model_dump", "schema"], 0)
@example(["name", "_id"], 7)
@settings(max_examples=35)
def test_missing_optional_key_stays_absent_in_lists_and_cache(names, count):
    """3ce4086c, 08bfc2b6, f530ca0f. Nested requiredness and key absence survive both round trips."""
    first, optional = names
    schema = cast(Any, TypedDict)("Record", {first: str, optional: NotRequired[ReadOnly[int]]})
    model, _ = handle_response_model(cast(Any, list)[schema], mode=Mode.TOOLS)
    rows = [{first: "a", optional: count}, {first: "b"}]
    payload = {"tasks": rows}
    value = cast(Any, model).model_validate(payload)
    assert type(value.tasks[0]).model_json_schema()["required"] == [first]
    assert json.loads(value.model_dump_json(round_trip=True)) == payload
    cache = AutoCache()
    store_cached_response(cache, "rows", value)
    for item in (
        type(value).model_validate_json(value.model_dump_json(round_trip=True)),
        load_cached_response(cache, "rows", type(value)),
    ):
        assert item is not None and item.model_dump(by_alias=True, exclude_unset=True) == payload
        a, b = item.tasks
        assert a[optional] == count and b[first] == "b" and optional not in b
        with pytest.raises(KeyError):
            b[optional]
