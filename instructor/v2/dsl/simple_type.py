from __future__ import annotations

import typing
from dataclasses import is_dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import EnumMeta
from inspect import isclass
from uuid import UUID

from pydantic import BaseModel, TypeAdapter, create_model
from pydantic.errors import PydanticSchemaGenerationError
from typing_extensions import TypeIs, is_typeddict

from instructor.v2.core.protocols import Model, TypeForm
from instructor.v2.core.utils import TYPE_ALIASES, UNION_ORIGINS, is_model
from instructor.v2.dsl.partial import Partial

T = typing.TypeVar("T")


def has_pydantic_schema(typehint: type) -> bool:
    """Check validation-schema support without retaining dynamically created classes."""
    try:
        TypeAdapter(typehint)
    except PydanticSchemaGenerationError:
        return False
    return True


class AdapterBase(BaseModel):
    pass


def unwrap_adapter(value: typing.Any) -> typing.Any:
    return value.content if AdapterBase in type(value).__mro__ else value


class ModelAdapter(typing.Generic[T]):
    """Represent simple response types in a single content field."""

    def __class_getitem__(cls, response_model: TypeForm[typing.Any]) -> Model:
        # Import at runtime to avoid circular import
        from instructor.v2.core.function_calls import ResponseSchema

        assert is_simple_type(response_model), "Only simple types are supported"
        return create_model(
            "Response",
            content=(response_model, ...),
            __doc__="Correctly Formatted and Extracted Response.",
            __base__=(AdapterBase, ResponseSchema),
        )


def validateIsSubClass(response_model: object) -> TypeIs[Model]:
    return is_model(response_model)


_NAMED = (*TYPE_ALIASES, typing.NewType)
_NATIVE_VALUES = (bytes, date, datetime, time, timedelta, Decimal, UUID, frozenset)
_SCALARS = (str, int, float, bool, *_NATIVE_VALUES)
_CONTAINERS = (dict, set, frozenset, tuple)


def is_simple_type(response_model: TypeForm[typing.Any]) -> bool:
    """Decide whether Python and Pydantic can represent a single content field."""
    origin = typing.get_origin(response_model)
    if origin in (list, typing.Iterable, Partial):
        args = typing.get_args(response_model)
        if len(args) != 1:
            return origin is list and not args
        return _simple_item(args[0], origin)
    target = origin or response_model
    return (
        response_model in _SCALARS + _CONTAINERS
        or origin in (typing.Annotated, typing.Literal, *UNION_ORIGINS, *_CONTAINERS)
        or isinstance(target, _NAMED)
        or is_dataclass(target)
        or isinstance(response_model, EnumMeta)
    )


def is_typed_dict(cls: typing.Any) -> bool:
    return is_typeddict(typing.get_origin(cls) or cls)


def _simple_item(item: typing.Any, origin: object) -> bool:
    base = typing.get_origin(item)
    if item in _SCALARS or base in UNION_ORIGINS:
        return True
    if origin is not list or is_typed_dict(item):
        return False
    return (
        base is not None
        or isinstance(item, _NAMED)
        or (isclass(item) and BaseModel not in item.__mro__ and has_pydantic_schema(item))
    )
