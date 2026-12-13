"""Response-model preparation helpers owned by the v2 runtime."""

from __future__ import annotations

import typing
from collections.abc import Iterable
from dataclasses import is_dataclass
from functools import reduce
from operator import or_
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, TypeVar, cast, get_args, get_origin, get_type_hints

from pydantic import BaseModel, Field, SerializationInfo, SerializerFunctionWrapHandler, create_model, model_serializer
from typing_extensions import NotRequired, ReadOnly, Required, overload

from instructor.v2.dsl.iterable import IterableModel
from instructor.v2.dsl.simple_type import _NATIVE_VALUES, ModelAdapter, has_pydantic_schema
from instructor.v2.dsl.simple_type import is_simple_type as _simple_type
from instructor.v2.dsl.simple_type import is_typed_dict as is_typed_dict

from .function_calls import ResponseSchema, _composite_key, _ModelCache, _response_schema_cache, response_schema
from .protocols import Model, TypeForm
from .utils import UNION_ORIGINS, is_model, reject_async_validators

M = TypeVar("M", bound=BaseModel)
_P = TypeVar("_P", bound=Model | None)


# Cache encoding explicitly requests Python field names, including synthesized
# TypedDict fields. The empty mapping also works with ordinary serializer contexts.
_CACHE_FIELD_NAMES_CONTEXT = MappingProxyType({})


class _TypedDictModel(ResponseSchema):
    """Add typed key reads without changing Pydantic iteration or field names."""

    _key_names: ClassVar[dict[str, str]]

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str):
            return self._key_names.get(key) in self.model_fields_set
        return key in iter(self)

    def __getitem__(self, key: str) -> Any:
        field = self._key_names[key]
        if field not in self.model_fields_set:
            raise KeyError(key)
        return getattr(self, field)

    @model_serializer(mode="wrap")
    def _round_trip_keys(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo) -> Any:
        values = handler(self)
        if info.round_trip is False:
            return values
        # Cache round trips need original keys and must not invent omitted keys.
        return {
            (name if info.context is _CACHE_FIELD_NAMES_CONTEXT else field.alias or name): values[key]
            for name, field in type(self).model_fields.items()
            if name in self.model_fields_set
            if (key := (field.serialization_alias or name) if info.by_alias else name) in values
        }


class _RecordLookup(_TypedDictModel):
    def get(self, key: str, default: Any = None) -> Any:
        return self[key] if key in self else default


def _bind(hint: Any, bindings: dict[Any, Any]) -> Any:
    if isinstance(hint, TypeVar):
        return bindings.get(hint, hint)
    if params := getattr(hint, "__parameters__", ()):
        return hint[tuple(bindings.get(p, p) for p in params)]
    return hint


def _typed_dict_to_model(typed_dict: Any) -> Model:
    """Bind generic arguments before compiling fields and checking cached revisions."""
    origin = get_origin(typed_dict) or typed_dict
    hints = origin.__annotations__.copy()
    if any(type(field) is not type for field in hints.values()):
        hints = get_type_hints(origin, include_extras=True)
    if args := get_args(typed_dict):
        bindings = dict(zip(origin.__parameters__, args, strict=True))
        hints = {name: _bind(hint, bindings) for name, hint in hints.items()}
    required = origin.__required_keys__
    if origin.__total__:
        required = required.union(hints.keys() - origin.__optional_keys__)
    shape = origin.__name__, required
    revisions: list[object] = [origin]
    key = _composite_key((id(origin), shape, tuple(hints)), hints.values(), revisions)
    return _typed_models.cached(key, (shape, hints), revisions)


def _record_field(annotation: Any, required: bool) -> tuple[Any, Any]:
    metadata: list[Any] = []
    while (origin := get_origin(annotation)) in (Required, NotRequired, ReadOnly, Annotated):
        annotation, *extra = get_args(annotation)
        if origin in (Required, NotRequired):
            required = origin is Required
        metadata[:0] = extra
    if metadata:
        annotation = Annotated[(annotation, *metadata)]
    return annotation, ... if required else None


def _compile_typed_dict(spec: tuple[tuple[str, frozenset[str]], dict[str, Any]]) -> Model:
    (title, required), annotations = spec
    reserved = set(dir(_TypedDictModel)) | {key for key in annotations if key.startswith("_")}
    taken = reserved | annotations.keys()
    fields: dict[str, Any] = {}
    for name, annotation in annotations.items():
        annotation, default = _record_field(annotation, name in required)
        if name not in reserved:
            fields[name] = (annotation, default)
            continue
        # Keep the wire key as an alias without shadowing another field or model method.
        alias = "field_" + name.removeprefix("_")
        while alias in taken:
            alias += "_"
        taken.add(alias)
        fields[alias] = (annotation, Field(default=default, alias=name))

    # A field named "get" was a readable attribute in 1.x.
    base = _TypedDictModel if "get" in fields else _RecordLookup
    model = create_model(title, __base__=base, **fields)
    model._key_names = dict(zip(annotations, fields, strict=True))
    return model


def is_simple_type(typehint: TypeForm[Any]) -> bool:
    return _simple_type(typehint)


def _structured_item(hint: Any) -> Any:
    """Return the task model for a structured item or union of structured items."""
    if is_model(hint):
        return hint
    if is_typed_dict(hint):
        return _typed_dict_to_model(hint)
    if get_origin(hint) not in UNION_ORIGINS:
        return None
    members = tuple(map(_structured_item, get_args(hint)))
    return None if None in members else reduce(or_, members)


_typed_models = _ModelCache(_compile_typed_dict)
_adapters = _ModelCache(ModelAdapter.__class_getitem__)
_iterables = _ModelCache(IterableModel)


def _iterable_item(item: Any) -> Any:
    match get_origin(item), item:
        case typing.Annotated, _ if (base := _structured_item(get_args(item)[0])) is not None:
            return Annotated[(base, *get_args(item)[1:])]
        case origin, _ if item in _NATIVE_VALUES or is_dataclass(origin or item):
            return item
        case _ if is_simple_type(item):
            return _adapters.resolve(item)
        case _, type() if not has_pydantic_schema(item):
            raise TypeError(f"response_model iterable elements must have a Pydantic validation schema; got {item!r}")
    return item


def _annotation_model(hint: Any) -> Model:
    if is_typed_dict(hint):
        return _typed_dict_to_model(hint)
    sequence = get_origin(hint) in (Iterable, list)
    item = next(iter(get_args(hint)), None)
    if sequence and (model := _structured_item(item)) is not None:
        return _iterables.resolve(model)
    if is_simple_type(hint):
        return _adapters.resolve(hint)
    if not sequence:
        return response_schema(hint)
    if item is None:
        raise ValueError("response_model must be parameterized, e.g. list[User] or Iterable[User]")
    return _iterables.resolve(_iterable_item(item))


@overload
def prepare_response_model(response_model: None) -> None: ...


@overload
def prepare_response_model(response_model: type[M]) -> type[M]: ...


@overload
def prepare_response_model(response_model: TypeForm[Any]) -> Model: ...


def prepare_response_model(response_model: TypeForm[Any] | None) -> Model | None:
    """Normalize a response annotation without changing the user's model."""
    if response_model is None:
        return None

    model: Any = response_model
    if not is_model(model):
        reject_async_validators(model)
        model = _annotation_model(model)

    # The generated subclass inherits validators and nested fields. Inspect
    # that effective class once, including live changes to any ancestor.
    if ResponseSchema not in model.__mro__:
        model = _response_schema_cache.resolve(model)
    reject_async_validators(model)
    return model


def _ensure_schema(model: _P) -> _P:
    """Accommodate direct handler calls without rescanning a prepared request."""
    if model is None or ResponseSchema in getattr(model, "__mro__", ()):
        return model
    return cast("_P", prepare_response_model(model))
