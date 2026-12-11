"""Retention and mutation contracts relevant to issue #2603.

Use weak references, not a list of generated classes: the latter creates the
retention being measured. Byte counts belong in the offline allocation probe.
"""

import gc
import weakref
from collections.abc import Iterable
from dataclasses import make_dataclass
from typing import Any

import pytest
from pydantic import BaseModel, create_model
from typing_extensions import TypedDict

import instructor
from instructor.function_calls import openai_schema as public_schema
from instructor.processing.function_calls import openai_schema as processing_schema
from instructor.utils.core import prepare_response_model as legacy_prepare
from instructor.v2.core.function_calls import openai_schema, response_schema
from instructor.v2.core.response_model import prepare_response_model
from instructor.v2.providers.openai.schema import generate_openai_schema
from instructor.v2.validation.async_validators import async_field_validator
from tests.v2._answers import User


class Nested(BaseModel):
    users: list[User]


class Record(TypedDict):
    name: str


@pytest.fixture(autouse=True)
def clear_schema_cache():
    generate_openai_schema.cache_clear()
    yield
    generate_openai_schema.cache_clear()


@pytest.mark.parametrize("with_schema", [False, True], ids=["prepare", "schema"])
def test_generated_classes_are_collectible(with_schema):
    cap = generate_openai_schema.cache_info().maxsize
    assert cap is not None
    hints = (User, Nested, list[User], Iterable[User], Record, list[Record], int)
    refs = set()
    # Batch collection across all shapes. Only the public schema LRU owns its keys.
    for _ in range(cap + 10 if with_schema else 10):
        for model in map(prepare_response_model, hints):
            assert model is not None
            refs.add(weakref.ref(model))
            if with_schema:
                generate_openai_schema(model)
    del model
    gc.collect()
    assert sum(ref() is not None for ref in refs) == (min(len(refs), cap) if with_schema else 0)
    generate_openai_schema.cache_clear()
    gc.collect()
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("nullable", [False, True])
def test_dynamic_input_and_wrapped_classes_are_released_after_eviction(nullable):
    cap = generate_openai_schema.cache_info().maxsize
    assert cap is not None
    refs = []
    for index in range(cap + 10):
        name = f"Ephemeral{index}"
        source: Any = (
            make_dataclass(name, [("value", int)], slots=True) if nullable else create_model(name, value=(int, ...))
        )
        prepared = prepare_response_model(source | None if nullable else source)
        assert prepared is not None
        refs.extend([weakref.ref(source), weakref.ref(prepared)])
        generate_openai_schema(prepared)
    del source, prepared
    gc.collect()
    assert all(ref() is None for ref in refs[:20])
    generate_openai_schema.cache_clear()
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_public_aliases_use_the_same_implementation():
    assert legacy_prepare is prepare_response_model
    assert instructor.openai_schema is public_schema
    assert public_schema is processing_schema is openai_schema is response_schema


def test_preparation_observes_source_rebuild_and_isolates_wrapper_mutation():
    source = create_model("Mutable", value=(int, 1))
    first = prepare_response_model(source)
    assert first is not None
    first.model_fields["value"].description = "wrapper-local"
    first.model_rebuild(force=True)
    source.model_fields["value"].default = 2
    source.model_fields["value"].description = "updated source"
    source.model_rebuild(force=True)
    second = prepare_response_model(source)
    assert second is not None
    assert second().model_dump()["value"] == 2
    assert first().model_dump()["value"] == 1
    assert second.model_fields["value"].description == "updated source"
    assert first.model_fields["value"].description == "wrapper-local"
    assert prepare_response_model(second) is second


def test_explicit_schema_cache_clear_refreshes_rebuilt_prepared_model():
    prepared = prepare_response_model(create_model("Mutable", value=(int, 1)))
    assert prepared is not None
    assert generate_openai_schema(prepared)["parameters"]["properties"]["value"]["default"] == 1
    prepared.model_fields["value"].default = 2
    prepared.model_rebuild(force=True)
    generate_openai_schema.cache_clear()
    assert generate_openai_schema(prepared)["parameters"]["properties"]["value"]["default"] == 2


@pytest.mark.parametrize("container", [lambda model: model, lambda model: list[model]], ids=["model", "list"])
def test_repeated_preparation_rechecks_new_nested_async_validator(container):
    child: Any = create_model("Child", value=(str, ...))
    parent = create_model("Parent", child=(child, ...))
    response_model = container(parent)
    prepare_response_model(response_model)

    @async_field_validator("value")
    async def reject(_cls, value):
        return value

    child.reject = reject
    with pytest.raises(ValueError, match="async validators are not supported"):
        prepare_response_model(response_model)
