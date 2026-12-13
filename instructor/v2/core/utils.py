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
    current: Any = func
    while callable(current) and id(current) not in seen:
        seen.add(id(current))
        match current:
            case _ if inspect.iscoroutinefunction(current) or inspect.iscoroutinefunction(type(current).__call__):
                return True
            case partial():
                current = current.func
            case _:
                current = getattr(current, "__wrapped__", None)
    return False


_SCHEMA_DATA = frozenset(("default", "metadata", "config", "serialization", "expected", "members"))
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


def _unseen(pending: list[V], skip: Iterable[int] = ()) -> Iterator[V]:
    """Pop each object once by identity. Callers push its children onto the same stack."""
    seen = set(skip)
    while pending:
        node = pending.pop()
        if id(node) not in seen:
            seen.add(id(node))
            yield node


def _compiled_models(root: type[sdk.pydantic.BaseModel]) -> tuple[type[sdk.pydantic.BaseModel], ...]:
    """Use Pydantic's resolved types, including references to function-local classes."""
    models = {root: None}
    pending: list[Any] = [root.__pydantic_core_schema__]
    for node in _unseen(pending):
        match node:
            case list() | tuple():
                pending.extend(reversed(node))
                continue
            case {"type": "model", "cls": cls}:
                models[cls] = None
            case _ if not isinstance(node, dict):
                continue
        # Literal/enum values are opaque. A field map can still use any of these names.
        skipped = _SCHEMA_DATA if isinstance(node.get("type"), str) else ()
        pending.extend(value for key, value in reversed(node.items()) if key not in skipped)
    return tuple(models)


def type_nodes(root: Any, *, metadata: bool = False) -> Iterator[Any]:
    """Walk reachable models in field order, optionally including JSON schema metadata."""
    pending = [root]
    for node in _unseen(pending, _LEAVES):
        if metadata:
            yield node
        match is_model(node):
            case False:
                pending.extend(_hint_children(node))
            case True if metadata:
                fields = reversed(node.model_fields.values())
                pending.extend(item for f in fields for item in (f, *f.metadata, f.annotation))
            case True if node.__pydantic_complete__:
                yield from _per_revision(node, _compiled_models)
            case _:
                yield node
                pending.extend(f.annotation for f in reversed(node.model_fields.values()))


def _hint_children(hint: Any) -> Iterable[Any]:
    match hint:
        case typing.NewType():
            return (hint.__supertype__,)
        case TypeVar():
            return (hint.__bound__, getattr(hint, "__default__", None), *hint.__constraints__)
        case _ if isinstance(hint, TYPE_ALIASES):
            return (hint.__value__,)
        case _ if (origin := get_origin(hint)) is not None:
            return (origin, *reversed(get_args(hint)))
        case _ if not isinstance(hint, type):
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
