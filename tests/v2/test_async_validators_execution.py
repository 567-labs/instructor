"""Async-validator response models must fail closed before provider execution."""

from __future__ import annotations

from typing import Annotated, Any, Generic, Optional, TypeVar

import pytest
from pydantic import BaseModel, Field, TypeAdapter
from typing_extensions import TypeAliasType

from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from instructor.v2.core.retry import retry_async_v2, retry_sync_v2
from instructor.v2.validation import async_field_validator, async_model_validator
from instructor.v2.validation.async_validators import model_declares_async_validators, reject_async_validators
from tests.coverage._streams import resolve


class Email(BaseModel):
    address: str

    @async_field_validator("address")
    async def must_contain_at(cls, value: str) -> str:
        if "@" not in value:
            raise ValueError("Invalid email address")
        return value.lower()


class Account(BaseModel):
    email: Email

    @async_model_validator()
    async def normalize(self) -> Account:
        return self


class Plain(BaseModel):
    value: int


class NestedEmails(BaseModel):
    values: list[int]
    emails: dict[str, tuple[list[Email], ...]]


T = TypeVar("T")


class Envelope(BaseModel, Generic[T]):
    items: list[T]


EmailGroups = TypeAliasType("EmailGroups", list[Email], type_params=(T,))


@pytest.mark.parametrize(
    "annotation,payload,expected",
    [
        (list[int], [1], [1]),
        (list[Plain], [{"value": 1}], [Plain(value=1)]),
        (dict[str, list[Plain]], {"a": [{"value": 1}]}, {"a": [Plain(value=1)]}),
        (tuple[list[int], Plain], [[1], {"value": 1}], ([1], Plain(value=1))),
        (Optional[list[Plain]], [{"value": 1}], [Plain(value=1)]),
        (Annotated[list[int], Field(min_length=1)], [1], [1]),
        (Envelope[int], {"items": [1]}, Envelope[int](items=[1])),
    ],
)
def test_supported_generic_models_validate_without_async_markers(annotation: Any, payload: Any, expected: Any) -> None:
    assert not model_declares_async_validators(annotation)
    assert reject_async_validators(annotation) is None
    assert TypeAdapter(annotation).validate_python(payload) == expected


@pytest.mark.parametrize(
    "response_model",
    [
        Email,
        Account,
        list[Email],
        dict[str, list[Email]],
        NestedEmails,
        list[NestedEmails],
        Envelope[Email],
        EmailGroups[int],
    ],
)
async def test_retry_rejects_async_validators_before_provider(asynchronous, response_model):
    def fail(**_kwargs):
        raise AssertionError("Unsupported validators must fail before calling the provider")

    retry = retry_async_v2 if asynchronous else retry_sync_v2
    with pytest.raises(ValueError, match="async validators are not supported"):
        result = retry(fail, response_model, Provider.OPENAI, Mode.TOOLS, None, 2, (), {}, True, None)
        await resolve(result, asynchronous)


def test_prepared_schema_sees_a_validator_added_to_a_nested_base(monkeypatch):
    import sys

    from instructor.v2.core.response_model import prepare_response_model

    class Child(Plain):
        pass

    with monkeypatch.context() as unloaded:
        unloaded.delitem(sys.modules, "instructor.v2.validation.async_validators")
        prepared = prepare_response_model(list[Child])

    @async_field_validator("value")
    async def validate_later(_cls, value):
        return value

    monkeypatch.setattr(Plain, "validate_later", validate_later, raising=False)
    with pytest.raises(ValueError, match=r"Child\.validate_later"):
        prepare_response_model(prepared)
