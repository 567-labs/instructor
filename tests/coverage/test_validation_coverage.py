import asyncio
from importlib import import_module
from typing import ClassVar

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel, ConfigDict, ValidationInfo, field_validator

import instructor.v2 as instructor_v2
from instructor.v2.core.errors import AsyncValidationError
from instructor.v2.validation import (
    ASYNC_MODEL_VALIDATOR_KEY,
    ASYNC_VALIDATOR_KEY,
    AsyncValidationContext,
    async_field_validator,
    async_model_validator,
)
from instructor.v2.validation.async_validators import model_declares_async_validators, run_async_validators


class ValidationInput(BaseModel):
    value: str
    last_info: ClassVar[ValidationInfo]

    @field_validator("value")
    @classmethod
    def remember_info(cls, value: str, info: ValidationInfo) -> str:
        cls.last_info = info
        return value.strip()


async def test_async_field_validators_keep_fields_and_use_pydantic_context():
    payload = ValidationInput.model_validate({"value": "  hello  "}, context={"suffix": "!"})
    info = ValidationInput.last_info

    @async_field_validator("value", "fallback")
    async def add_suffix(cls, value: str, info: ValidationInfo) -> str:
        assert cls is ValidationInput
        assert isinstance(info.context, dict)
        return value + info.context["suffix"]

    fields, original, needs_info = getattr(add_suffix, ASYNC_VALIDATOR_KEY)
    assert fields == ("value", "fallback")
    assert original is add_suffix
    assert needs_info is True
    assert await add_suffix(ValidationInput, payload.value, info) == "hello!"

    @async_field_validator("value")
    async def uppercase(cls, value: str) -> str:
        assert cls is ValidationInput
        return value.upper()

    fields, original, needs_info = getattr(uppercase, ASYNC_VALIDATOR_KEY)
    assert (fields, original, needs_info) == (("value",), uppercase, False)
    assert await uppercase(ValidationInput, payload.value) == "HELLO"


def test_async_field_validator_rejects_invalid_info_signatures():
    async def wrong_name(_cls, value: str, _context: ValidationInfo) -> str:
        return value

    with pytest.raises(ValueError, match="optional info parameter"):
        async_field_validator("value")(wrong_name)
    assert not hasattr(wrong_name, ASYNC_VALIDATOR_KEY)

    async def wrong_type(_cls, value: str, info: dict) -> str:
        return value + info.get("suffix", "")

    with pytest.raises(ValueError, match="must be of type ValidationInfo"):
        async_field_validator("value")(wrong_type)
    assert not hasattr(wrong_type, ASYNC_VALIDATOR_KEY)


async def test_async_model_validators_keep_callable_and_use_pydantic_context():
    payload = ValidationInput.model_validate({"value": "  hello  "}, context={"suffix": "?"})
    info = ValidationInput.last_info

    @async_model_validator()
    async def append_suffix(model: ValidationInput, info: ValidationInfo):
        assert isinstance(info.context, dict)
        return model.model_copy(update={"value": model.value + info.context["suffix"]})

    original, needs_info = getattr(append_suffix, ASYNC_MODEL_VALIDATOR_KEY)
    assert original is append_suffix
    assert needs_info is True
    assert (await append_suffix(payload, info)).value == "hello?"

    @async_model_validator()
    async def uppercase(model: ValidationInput):
        return model.model_copy(update={"value": model.value.upper()})

    original, needs_info = getattr(uppercase, ASYNC_MODEL_VALIDATOR_KEY)
    assert (original, needs_info) == (uppercase, False)
    assert (await uppercase(payload)).value == "HELLO"


class Number(BaseModel):
    model_config = ConfigDict(frozen=True)
    value: int

    @async_field_validator("value")
    async def increment(cls, value, *, info: ValidationInfo):
        assert info.context is not None
        return value + info.context["offset"]

    @async_model_validator()
    async def check(self, info: ValidationInfo, /):
        if info.context and info.context.get("reject"):
            raise ValueError(str(self.value))


class Group(BaseModel):
    children: dict[str, tuple[Number, list[Number]]]
    last: Number


@given(st.lists(st.integers(), min_size=2, max_size=12), st.integers())
async def test_async_errors_collect_in_field_and_item_order(values, offset):
    """ed55bdbb. Model errors across nested containers must include every failing item."""
    first, *rest, last = [Number(value=n) for n in values]
    group = Group(children={"all": (first, rest)}, last=last)
    with pytest.raises(AsyncValidationError) as failure:
        await run_async_validators(group, context={"offset": offset, "reject": True})
    assert [str(e) for e in failure.value.errors] == [str(n + offset) for n in values]
    assert [item.value for item in [first, *rest, last]] == values


@given(values=st.sets(st.integers(), min_size=1, max_size=10))
@pytest.mark.parametrize("container", [set, frozenset])
async def test_unordered_validation_preserves_types_and_aggregates_failures(values, container):
    """ed55bdbb. Set order is unspecified but every unique member is validated."""
    original = container(Number(value=n) for n in values)
    transformed = await run_async_validators(original, context={"offset": 1})
    assert type(transformed) is container
    assert {item.value for item in transformed} == {n + 1 for n in values}
    assert {item.value for item in original} == values
    with pytest.raises(AsyncValidationError) as failure:
        await run_async_validators(original, context={"offset": 0, "reject": True})
    assert sorted(str(e) for e in failure.value.errors) == sorted(map(str, values))


def test_async_model_validator_rejects_invalid_signatures():
    async def too_many(model: ValidationInput, info: ValidationInfo, extra: str):
        assert isinstance(info.context, dict)
        return model.model_copy(update={"value": model.value + info.context["suffix"] + extra})

    with pytest.raises(ValueError, match="Invalid Parameter Count"):
        async_model_validator()(too_many)
    assert not hasattr(too_many, ASYNC_MODEL_VALIDATOR_KEY)

    async def wrong_name(model: ValidationInput, context: ValidationInfo):
        assert isinstance(context.context, dict)
        return model.model_copy(update={"value": model.value + context.context["suffix"]})

    with pytest.raises(ValueError, match="optional info parameter"):
        async_model_validator()(wrong_name)
    assert not hasattr(wrong_name, ASYNC_MODEL_VALIDATOR_KEY)

    async def wrong_type(model: ValidationInput, info: dict):
        return model.model_copy(update={"value": model.value + info.get("suffix", "")})

    with pytest.raises(ValueError, match="must be of type ValidationInfo"):
        async_model_validator()(wrong_type)
    assert not hasattr(wrong_type, ASYNC_MODEL_VALIDATOR_KEY)


def test_async_validation_context_preserves_context_object():
    context = {"request_id": "req-123", "attempt": 2}
    validation_context = AsyncValidationContext(context)

    assert validation_context.context is context
    assert validation_context.context == {"request_id": "req-123", "attempt": 2}


def test_v2_rejects_an_unknown_public_attribute():
    with pytest.raises(AttributeError) as exc_info:
        _ = instructor_v2.not_an_instructor_export  # ty: ignore[unresolved-attribute]

    assert str(exc_info.value) == ("module 'instructor.v2' has no attribute 'not_an_instructor_export'")


def test_v2_loads_and_caches_public_attributes_and_modules(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delitem(instructor_v2.__dict__, "Mode", raising=False)
    monkeypatch.delitem(instructor_v2.__dict__, "providers", raising=False)

    mode = instructor_v2.Mode
    providers = instructor_v2.providers

    assert mode is import_module("instructor.v2.core.mode").Mode
    assert providers is import_module("instructor.v2.providers")
    assert instructor_v2.__dict__["Mode"] is mode
    assert instructor_v2.__dict__["providers"] is providers


def test_legacy_async_decorators_have_the_same_identity():
    import instructor.validation.async_validators as legacy
    from instructor.v2.validation import async_validators as current

    assert legacy.async_field_validator is current.async_field_validator
    assert legacy.async_model_validator is current.async_model_validator


class Markers(BaseModel):
    value: int

    @async_field_validator("value")
    @classmethod
    async def increment(cls, value: int) -> int:
        assert cls is Markers
        return value + 1

    @classmethod
    @async_field_validator("value")
    async def twice(cls, value: int) -> int:
        return 2 * value


@given(st.integers(), st.integers(1, 5))
def test_both_classmethod_orders_run_in_declaration_order(value: int, copies: int) -> None:
    original = Markers(value=value)
    repeated = [original] * copies
    assert model_declares_async_validators(list[Markers])
    updated = asyncio.run(run_async_validators(repeated, context=None))
    assert [x.value for x in updated] == [2 * (value + 1)] * copies
    assert original.value == value


@given(st.integers(1, 8))
def test_cyclic_objects_report_validation_errors(depth: int) -> None:
    root: list[object] = []
    leaf = root
    for _ in range(depth):
        next_leaf: list[object] = []
        leaf.append({"next": next_leaf})
        leaf = next_leaf
    leaf.append(root)
    with pytest.raises(AsyncValidationError, match="Cyclic input") as exc:
        asyncio.run(run_async_validators(root, context=None))
    assert len(exc.value.errors) == 1
