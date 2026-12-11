"""Explicit depth-first validation of Pydantic models and their nested containers."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from inspect import Parameter, signature
from typing import Any, TypeVar, cast

from pydantic import BaseModel, ValidationInfo

from instructor.v2.core.errors import AsyncValidationError
from instructor.v2.core.utils import type_nodes

ASYNC_VALIDATOR_KEY = "__async_validator__"
ASYNC_MODEL_VALIDATOR_KEY = "__async_model_validator__"
T = TypeVar("T", bound=Callable[..., Any] | classmethod)
V = TypeVar("V")


class AsyncValidationContext:
    """Carry context through async validation hooks."""

    def __init__(self, context: dict[str, Any]):
        self.context = context


def _validator(*fields: str) -> Callable[[T], T]:
    def decorate(member: T) -> T:
        func = member.__func__ if isinstance(member, (classmethod, staticmethod)) else member
        params = signature(func).parameters
        if not fields and len(params) > 2:
            raise ValueError("Invalid Parameter Count!")
        needs_info = len(params) == (3 if fields else 2)
        if needs_info:
            if "info" not in params:
                raise ValueError("Async validator can only have a value parameter and an optional info parameter")
            if params["info"].annotation not in (ValidationInfo, "ValidationInfo"):
                raise ValueError("Async validator info parameter must be of type ValidationInfo")
            cast(Any, func).__async_keyword_info__ = params["info"].kind is Parameter.KEYWORD_ONLY
        if fields:
            setattr(func, ASYNC_VALIDATOR_KEY, (fields, func, needs_info))
        else:
            setattr(func, ASYNC_MODEL_VALIDATOR_KEY, (func, needs_info))
        return member

    return decorate


def async_field_validator(field: str, *fields: str) -> Callable[[T], T]:
    """Mark a field validator for explicit asynchronous validation."""
    return _validator(field, *fields)


def async_model_validator() -> Callable[[T], T]:
    """Mark a model validator for explicit asynchronous validation."""
    return _validator()


@cache
def _framework():
    from instructor.v2.core.function_calls import ResponseSchema
    from instructor.v2.dsl.simple_type import AdapterBase

    # These are generated slots, not user methods. Learn the names from
    # an empty model so they match the installed Pydantic version.
    metadata = vars(AdapterBase).keys() | {
        "__annotations__",
        "__wrapped__",
        "__instructor_source_validator__",
        "__instructor_compiled__",
    }
    return {object, BaseModel, ResponseSchema}, metadata


def _methods(cls: type[BaseModel]) -> dict[str, Any]:
    bases, metadata = _framework()
    return {
        name: member.__func__ if isinstance(member, (classmethod, staticmethod)) else member
        for base in reversed(cls.__mro__)
        if base not in bases and not vars(base).keys() <= metadata
        for name, member in vars(base).items()
        if name not in metadata
    }


def model_declares_async_validators(model_cls: Any) -> bool:
    """Check the model and nested types for asynchronous validators."""
    return _find_validator(model_cls) is not None


class _Validation:
    def __init__(self, context: dict[str, Any] | None):
        self.context = context
        self.errors: list[ValueError] = []
        self.active: set[int] = set()

    async def apply(self, info: AsyncValidationContext, check: Callable[..., Any], needs_info: bool, *args: Any) -> Any:
        try:
            if needs_info and getattr(check, "__async_keyword_info__", False):
                return await check(*args, info=info)
            return await check(*args, info) if needs_info else await check(*args)
        except ValueError as exc:
            self.errors.append(exc)
            return args[-1]

    async def model(self, model: BaseModel) -> BaseModel:
        cls = type(model)
        info = AsyncValidationContext(self.context if self.context is not None else {})
        values = {key: await self.visit(getattr(model, key)) for key in cls.model_fields}
        methods = _methods(cls).values()
        for method in methods:
            if marker := getattr(method, ASYNC_VALIDATOR_KEY, None):
                names, check, needs_info = marker
                for name in names:
                    if name in values:
                        values[name] = await self.apply(info, check, needs_info, cls, values[name])
        changes = {k: v for k, v in values.items() if v is not getattr(model, k)}
        if changes:
            model = model.model_copy(update=changes)
        for method in methods:
            if marker := getattr(method, ASYNC_MODEL_VALIDATOR_KEY, None):
                if (result := await self.apply(info, *marker, model)) is not None:
                    model = result
        return model

    async def visit(self, item: Any) -> Any:
        if not isinstance(item, (BaseModel, dict, list, tuple, set, frozenset)):
            return item
        if id(item) in self.active:
            self.errors.append(ValueError("Cyclic input in async validation"))
            return item
        self.active.add(id(item))
        before = len(self.errors)
        if isinstance(item, BaseModel):
            updated = await self.model(item)
        elif isinstance(item, dict):
            updated = {k: await self.visit(v) for k, v in item.items()}
        else:
            # Use built-in containers. Subclass constructors may have other arguments.
            container = next(cls for cls in (list, tuple, set, frozenset) if isinstance(item, cls))
            updated = container([await self.visit(v) for v in item])
        self.active.remove(id(item))
        return updated if len(self.errors) == before else item


async def run_async_validators(value: V, *, context: dict[str, Any] | None) -> V:
    """Aggregate failures without committing failed child results."""
    validation = _Validation(context)
    result = await validation.visit(value)
    if errors := validation.errors:
        summary = "; ".join(map(str, errors))
        raise AsyncValidationError(f"Async validation failed for {type(value).__name__}: {summary}", errors=errors)
    return cast(V, result)


def _find_validator(root: Any) -> str | None:
    # Inherited and nested validators can change without a model rebuild.
    for model in type_nodes(root):
        for name, method in _methods(model).items():
            if getattr(method, ASYNC_VALIDATOR_KEY, None) or getattr(method, ASYNC_MODEL_VALIDATOR_KEY, None):
                return f"{model.__name__}.{name}"
    return None


def reject_async_validators(response_model: Any) -> None:
    """Reject implicit execution. Call run_async_validators explicitly instead."""
    if response_model is not None and (name := _find_validator(response_model)):
        raise ValueError(
            f"{name}: Instructor async validators are not supported by the runtime. "
            "Use Pydantic validators or explicitly await validation before consuming results."
        )
