from __future__ import annotations
from inspect import isclass
import typing
from pydantic import BaseModel, TypeAdapter, create_model
from pydantic.errors import PydanticSchemaGenerationError
from enum import Enum

from typing_extensions import TypeAliasType

from instructor.v2.dsl.partial import Partial

from instructor.v2.core.utils import UNION_ORIGINS

T = typing.TypeVar("T")

_STDLIB_TYPE_ALIAS_TYPE = getattr(typing, "TypeAliasType", None)
_TYPE_ALIAS_TYPES: tuple[type, ...] = (
    (_STDLIB_TYPE_ALIAS_TYPE, TypeAliasType)
    if _STDLIB_TYPE_ALIAS_TYPE is not None
    and _STDLIB_TYPE_ALIAS_TYPE is not TypeAliasType
    else (TypeAliasType,)
)


def _is_type_alias(typehint: typing.Any) -> bool:
    return isinstance(typehint, _TYPE_ALIAS_TYPES) or (
        not isclass(typehint) and hasattr(typehint, "__supertype__")
    )


def _unwrap_type_alias(typehint: typing.Any) -> typing.Any:
    """Unwrap TypeAliasType (__value__) and NewType (__supertype__) wrappers."""
    seen: set[int] = set()
    current = typehint
    while id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, _TYPE_ALIAS_TYPES):
            current = current.__value__
        elif not isclass(current) and hasattr(current, "__supertype__"):
            current = current.__supertype__
        else:
            break
    return current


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
    return (
        typing.cast(typing.Any, value).content
        if isinstance(value, AdapterBase)
        else value
    )


class ModelAdapter(typing.Generic[T]):
    """
    Accepts a response model and returns a BaseModel with the response model as the content.
    """

    def __class_getitem__(cls, response_model: type[BaseModel]) -> type[BaseModel]:
        # Import at runtime to avoid circular import
        from instructor.v2.core.function_calls import ResponseSchema

        assert is_simple_type(response_model), "Only simple types are supported"
        return create_model(
            "Response",
            content=(response_model, ...),
            __doc__="Correctly Formatted and Extracted Response.",
            __base__=(AdapterBase, ResponseSchema),
        )


def validateIsSubClass(response_model: type):
    """Only concrete classes can be checked with issubclass, including on 3.9."""
    if typing.get_origin(response_model) is not None:
        return False
    return issubclass(response_model, BaseModel)


def is_simple_type(
    response_model: type[BaseModel] | str | int | float | bool | typing.Any,
) -> bool:
    # ! we're getting mixes between classes and instances due to how we handle some
    # ! response model types, we should fix this in later PRs

    try:
        if isclass(response_model) and validateIsSubClass(response_model):
            return False
    except TypeError:
        # ! In versions < 3.11, typing.Iterable is not a class, so we can't use isclass
        # ! for now if `response_model` is an Iterable isclass and issubclass will raise
        # ! TypeError, so we need to check if `response_model` is an Iterable
        # ! This is a workaround for now, we should fix this in later PRs
        return False

    # Get the origin of the response model
    origin = typing.get_origin(response_model)

    # Handle special case for list[int | str], list[Union[int, str]] or similar type patterns
    # Identify a list type by checking for various origins it might have
    if origin in {typing.Iterable, Partial, list}:
        # For list types, check the contents before deciding
        if origin is list:
            # Extract the inner types from the list
            args = typing.get_args(response_model)
            if args and len(args) == 1:
                inner_arg = args[0]
                # Special handling for Union types
                inner_origin = typing.get_origin(inner_arg)

                if inner_origin in UNION_ORIGINS:
                    return True

                # Check if inner type is a BaseModel - if so, not a simple type
                try:
                    if isclass(inner_arg) and issubclass(inner_arg, BaseModel):
                        return False
                except TypeError:
                    pass

                # Unwrap TypeAliasType and NewType aliases to check the underlying type
                if _is_type_alias(inner_arg):
                    underlying = _unwrap_type_alias(inner_arg)
                    try:
                        if isclass(underlying) and issubclass(underlying, BaseModel):
                            return False
                    except TypeError:
                        pass
                    return has_pydantic_schema(inner_arg)

                # Leave invalid annotations to the response-model guard.
                if not isclass(inner_arg) and inner_origin is None:
                    return False

                if isclass(inner_arg) and not has_pydantic_schema(inner_arg):
                    return False

                # Preserve adapters for all supported Pydantic scalar types.
                return True

            # If no args or unknown pattern, treat as simple list
            return len(args) == 0

        # Extract the inner types from the list for other iterable types
        args = typing.get_args(response_model)
        if args and len(args) == 1:
            inner_arg = args[0]
            # Special handling for Union types
            inner_origin = typing.get_origin(inner_arg)

            if inner_origin in UNION_ORIGINS:
                return True

            # Preserve the legacy scalar-only rule for typing.Iterable origins.
            if inner_arg in {str, int, float, bool}:
                return True

        # For other iterable patterns, return False (e.g., streaming types)
        return False

    if response_model in {
        str,
        int,
        float,
        bool,
        dict,
        set,
        tuple,
    }:
        return True

    # If the response_model is a simple type like annotated
    if origin in {
        typing.Annotated,
        typing.Literal,
        *UNION_ORIGINS,
        list,  # origin of List[T] is list
        dict,
        set,
        tuple,
    }:
        return True

    if isclass(response_model) and issubclass(response_model, Enum):
        return True

    return False
