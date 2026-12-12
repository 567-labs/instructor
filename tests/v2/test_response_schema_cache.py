"""Model identity, schema cache invalidation and weak ownership (#2603)."""

from __future__ import annotations

from functools import reduce
from operator import or_
from types import GenericAlias
from typing import Annotated, Any, Literal, cast

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel, Field, create_model
from typing_extensions import TypedDict

from instructor.v2.core.function_calls import ResponseSchema, _response_schema_cache, response_schema
from instructor.v2.core.response_model import prepare_response_model
from instructor.v2.dsl.iterable import IterableBase
from instructor.v2.dsl.simple_type import AdapterBase
from instructor.v2.providers.openai.schema import generate_openai_schema


class User(BaseModel):
    """A user with name and age."""

    name: str
    age: int


def test_wrapping_preserves_identity_bases_and_schema():
    _response_schema_cache.clear()
    wrapped = response_schema(User)
    assert wrapped is response_schema(User) is prepare_response_model(User) is prepare_response_model(wrapped)
    assert issubclass(wrapped, User) and issubclass(wrapped, ResponseSchema)
    assert generate_openai_schema(wrapped) == generate_openai_schema(User)
    assert prepare_response_model(None) is None


@pytest.mark.parametrize("scalar", [int, str])
def test_schema_requires_a_model(scalar):
    with pytest.raises(TypeError, match="pydantic.BaseModel"):
        response_schema(scalar)


@pytest.mark.parametrize("hint", [int, str, list[int], tuple[str, ...], dict[str, list[int]], list[User]])
def test_memoized_adapters_keep_their_expected_base(hint):
    model = prepare_response_model(hint)
    assert model is not None and model is prepare_response_model(hint)
    assert issubclass(model, ResponseSchema)
    assert issubclass(model, IterableBase if hint == list[User] else AdapterBase)


@pytest.mark.parametrize("typed", [False, True])
@given(st.permutations([str, int, float, bool]))
def test_union_cache_respects_member_order(typed, members):
    """4779f25a, 72f7bc9d. Python union equality ignores order, JSON Schema exposes it."""
    forward = GenericAlias(list, reduce(or_, members))
    backward = GenericAlias(list, reduce(or_, reversed(members)))
    assert forward == backward
    if typed:
        record = cast(Any, TypedDict)("Record", {"content": forward})
        first = prepare_response_model(record)
        record.__annotations__["content"] = backward
        second = prepare_response_model(record)
    else:
        first, second = (prepare_response_model(cast(Any, hint)) for hint in (forward, backward))
    assert first is not second

    def order(model):
        return model.model_json_schema()["properties"]["content"]["items"]["anyOf"]

    assert order(first) == order(second)[::-1]


def test_literal_bool_and_int_keep_distinct_wire_types():
    values: list[Any] = [Literal[True], Literal[1], Literal[False], Literal[0]]
    models = [prepare_response_model(value) for value in values]
    assert len(set(models)) == 4
    assert models == [prepare_response_model(value) for value in values]


@pytest.mark.parametrize("record", [False, True])
def test_generic_cache_does_not_freeze_annotated_metadata(record):
    spec = Field(description="before")
    hint: Any = list[Annotated[int, spec]]
    if record:
        hint = cast(Any, TypedDict)("Row", {"content": hint})
    first = prepare_response_model(hint)
    spec.description = "after"
    second = prepare_response_model(hint)
    assert second is not None and second is not first
    assert second.model_json_schema()["properties"]["content"]["items"]["description"] == "after"


def test_repeated_preparation_hits_openai_schema_cache():
    _response_schema_cache.clear()
    generate_openai_schema.cache_clear()
    for _ in range(10):
        generate_openai_schema(prepare_response_model(User))
    info = generate_openai_schema.cache_info()
    assert (info.hits, info.misses) == (9, 1)
    generate_openai_schema.cache_clear()


def test_distinct_dynamic_models_reuse_only_their_own_live_wrappers() -> None:
    first = create_model("Dynamic", value=(str, ...))
    second = create_model("Dynamic", value=(int, ...))
    first_wrapper = response_schema(first)
    second_wrapper = response_schema(second)
    assert response_schema(first) is first_wrapper
    assert response_schema(second) is second_wrapper
    assert first_wrapper is not second_wrapper


def test_wrapper_and_dynamic_source_are_collectible():
    import gc
    import weakref

    def build():
        model = create_model("EphemeralInput", value=(int, ...))
        wrapped = response_schema(model)
        return weakref.ref(model), weakref.ref(wrapped)

    model, wrapped = build()
    gc.collect()
    assert wrapped() is None
    assert model() is None


def test_rebuilding_the_input_invalidates_its_wrapper():
    class Editable(BaseModel):
        value: int

    row = cast(Any, TypedDict)("Row", {"values": list[Editable]})
    hints: list[Any] = [row, list[Editable | User], dict[str, Editable]]
    originals = [prepare_response_model(hint) for hint in hints]
    assert originals == [prepare_response_model(hint) for hint in hints]
    Editable.model_rebuild(force=True)
    assert all(prepare_response_model(hint) is not original for hint, original in zip(hints, originals, strict=True))
    first = response_schema(Editable)
    Editable.model_fields["value"].annotation = str
    Editable.model_rebuild(force=True)
    second = response_schema(Editable)
    assert first is not second
    assert second.model_json_schema()["properties"]["value"]["type"] == "string"


@pytest.mark.parametrize("typed", [True, False])
def test_concurrent_requests_share_the_same_live_wrapper(typed):
    from concurrent.futures import ThreadPoolExecutor

    class Shared(BaseModel):
        name: str

    class Record(TypedDict):
        name: str

    with ThreadPoolExecutor(max_workers=4) as pool:
        models = list(pool.map(prepare_response_model, [Record if typed else Shared] * 12))
    assert all(model is models[0] for model in models)


def test_generated_models_follow_rebuilds_and_keep_custom_cadence_private():
    from instructor import Instructor

    class Editable(BaseModel):
        value: int

    client = Instructor(client=None, create=lambda **kw: kw["response_model"])

    def partial(interval=1):
        return client.create_partial(response_model=Editable, messages=[], snapshot_interval=interval)

    first = partial()
    grouped = partial(16)
    assert first is partial() and grouped is not first
    assert not hasattr(Editable, "__instructor_snapshot_interval__")
    assert getattr(first, "__instructor_snapshot_interval__", 1) == 1
    assert getattr(grouped, "__instructor_snapshot_interval__", 1) == 16

    items = prepare_response_model(list[Editable])
    assert items is prepare_response_model(list[Editable])
    assert prepare_response_model(int) is prepare_response_model(int)
    Editable.model_fields["value"].annotation = str
    Editable.model_rebuild(force=True)
    assert items is not prepare_response_model(list[Editable])
    assert first is not partial()


@given(st.integers())
def test_nested_typed_dict_edits_invalidate_the_outer_schema(value):
    class Inner(TypedDict):
        value: int

    outer = cast(Any, TypedDict)("Outer", {"payload": Inner})
    before = prepare_response_model(outer)
    numeric: Any = prepare_response_model(Inner)
    assert numeric is prepare_response_model(Inner)
    assert numeric.model_validate({"value": value}).value == value
    Inner.__annotations__["value"] = str
    textual: Any = prepare_response_model(Inner)
    assert textual is not numeric and textual.model_validate({"value": str(value)}).value == str(value)
    after = prepare_response_model(outer)
    assert before is not after
    payload = {"payload": {"value": str(value)}}
    assert before.model_validate(payload).model_dump()["payload"]["value"] == value
    assert after.model_validate(payload).model_dump() == payload


def test_optional_models_follow_rebuilds_and_do_not_keep_sources_alive():
    import gc
    import weakref

    from instructor import Partial

    def build():
        source = create_model("Measurement", value=(int, ...))
        wrapped: Any = Partial[source]
        first = wrapped.get_partial_model()
        assert first is wrapped.get_partial_model()
        wrapped.model_fields["value"].annotation = str
        wrapped.model_rebuild(force=True)
        second = wrapped.get_partial_model()
        assert second is not first
        assert first.model_validate({"value": "7"}).value == 7
        assert second.model_validate({"value": "seven"}).value == "seven"
        return [weakref.ref(cls) for cls in (source, wrapped, first, second)]

    refs = build()
    gc.collect()
    assert all(ref() is None for ref in refs)
