"""Small generic helpers owned by the v2 runtime."""

from __future__ import annotations

import inspect
import re
import sys
import typing
from collections.abc import Awaitable, Callable, Iterable, Iterator
from dataclasses import is_dataclass
from functools import partial
from types import UnionType
from typing import Any, Generic, TypeVar, Union, cast, get_args, get_origin

from typing_extensions import TypeAliasType, TypeIs, is_typeddict

from instructor import _optional as sdk

UNION_ORIGINS = (Union, UnionType)
# typing_extensions and Python 3.12+ may expose distinct alias classes.
TYPE_ALIASES = (TypeAliasType, getattr(typing, "TypeAliasType", TypeAliasType))

R_co = TypeVar("R_co", covariant=True)
_validation_error_original_str: Callable[[sdk.pydantic.ValidationError], str] | None = None


def is_model(hint: object) -> TypeIs[type[sdk.pydantic.BaseModel]]:
    """Recognize a concrete model class, excluding typing aliases and proxy instances."""
    return isinstance(hint, type) and sdk.pydantic.BaseModel in hint.__mro__


def is_async(func: Callable[..., Any]) -> bool:
    """Detect async functions and callable instances through wrappers and partials."""
    seen: set[int] = set()
    while id(func) not in seen:
        seen.add(id(func))
        if inspect.iscoroutinefunction(func) or inspect.iscoroutinefunction(type(func).__call__):
            return True
        wrapped = func.func if isinstance(func, partial) else getattr(func, "__wrapped__", None)
        if not callable(wrapped):
            break
        func = wrapped
    return False


_LEAVES = frozenset(map(id, (int, str, bool, float, list, dict, tuple, set)))


def reject_async_validators(response_model: Any) -> None:
    # No Instructor decorator can exist until its defining module loads.
    # Look up the live module each time so late imports and new methods still count.
    if "instructor.v2.validation.async_validators" in sys.modules:
        from instructor.v2.validation.async_validators import reject_async_validators as check

        check(response_model)


V = TypeVar("V")


def _map_result(value: Any, parse: Callable[[Any], V]) -> V | Awaitable[V]:
    """Apply a synchronous transformation once the SDK result is available."""
    if inspect.isawaitable(value):

        async def finish() -> V:
            return parse(await value)

        return finish()
    return parse(value)


def _per_revision(model: type[sdk.pydantic.BaseModel], build: Callable[[type[sdk.pydantic.BaseModel]], V]) -> V:
    """Keep derived data on its model only, until Pydantic replaces the validator."""
    revision = model.__pydantic_validator__
    entry = vars(model).get("__instructor_compiled__")  # Never inherit a parent's results.
    if entry is None or entry[0] is not revision:
        entry = revision, {}
        cast(Any, model).__instructor_compiled__ = entry
    results = entry[1]
    if build not in results:
        results[build] = build(model)
    return results[build]


def _compiled_models(root: type[sdk.pydantic.BaseModel]) -> tuple[type[sdk.pydantic.BaseModel], ...]:
    """Use Pydantic's resolved types, including references to function-local classes."""
    models = {root: None}
    visited: set[int] = set()
    pending: list[Any] = [root.__pydantic_core_schema__]
    while pending:
        node = pending.pop()
        if not isinstance(node, (list, tuple, dict)) or id(node) in visited:
            continue
        visited.add(id(node))
        if not isinstance(node, dict):
            pending.extend(reversed(node))
            continue
        kind = node.get("type")
        if kind == "model":
            models[node["cls"]] = None
        # A field map can have properties named default, metadata or config.
        skipped = ("default", "metadata", "config", "serialization") if isinstance(kind, str) else ()
        pending.extend(value for key, value in reversed(node.items()) if key not in skipped)
    return tuple(models)


def _field_hints(model: type[sdk.pydantic.BaseModel], metadata: bool) -> Iterator[Any]:
    for field in reversed(model.model_fields.values()):
        if metadata:
            yield field
            yield from field.metadata
        yield field.annotation


def type_nodes(root: Any, *, metadata: bool = False) -> Iterator[Any]:
    """Walk reachable models in field order, optionally including JSON schema metadata."""
    pending = [root]
    seen = set(_LEAVES)
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if not is_model(node):
            pending.extend(_hint_children(node))
            if metadata:
                yield node
        elif not metadata and node.__pydantic_complete__:
            yield from _per_revision(node, _compiled_models)
        else:
            yield node
            pending.extend(_field_hints(node, metadata))


def _hint_children(hint: Any) -> Iterable[Any]:
    if isinstance(hint, TYPE_ALIASES):
        return (hint.__value__,)
    if isinstance(hint, typing.NewType):
        return (hint.__supertype__,)
    if isinstance(hint, TypeVar):
        return (hint.__bound__, getattr(hint, "__default__", None), *hint.__constraints__)
    if (origin := get_origin(hint)) is not None:
        return (origin, *reversed(get_args(hint)))
    if not isinstance(hint, type):
        return getattr(hint, "models", ()) or ()
    record = is_typeddict(hint) or is_dataclass(hint)
    annotations = typing.get_type_hints(hint, include_extras=True) if record else getattr(hint, "__annotations__", {})
    return annotations.values()


class classproperty(Generic[R_co]):
    """Descriptor for class-level properties."""

    def __init__(self, method: Callable[[Any], R_co]) -> None:
        self.cproperty = method

    def __get__(self, _instance: object, cls: type[Any]) -> R_co:
        return self.cproperty(cls)


def disable_pydantic_error_url() -> None:
    """Disable generated documentation links in Pydantic ValidationError messages."""
    global _validation_error_original_str
    if _validation_error_original_str is None:
        from pydantic import ValidationError

        _validation_error_original_str = original = ValidationError.__str__
        link = re.compile(r"\n    For further information visit https://errors\.pydantic\.dev/\d+\.\d+/v/\w+$", re.M)
        cast(Any, ValidationError).__str__ = lambda error: link.sub("", original(error))
