"""Response-model preparation helpers owned by the v2 runtime."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import is_dataclass
from functools import reduce
from operator import or_
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, TypeVar, cast, get_args, get_origin, get_type_hints

from pydantic import BaseModel, Field, SerializationInfo, SerializerFunctionWrapHandler, create_model, model_serializer
from typing_extensions import NotRequired, ReadOnly, Required, is_typeddict, overload

from instructor.v2.core.function_calls import ResponseSchema, _alias_key, _ModelCache, response_schema
from instructor.v2.core.protocols import Model, TypeForm
from instructor.v2.core.utils import UNION_ORIGINS, is_model, reject_async_validators
from instructor.v2.dsl.iterable import IterableModel
from instructor.v2.dsl.simple_type import _NATIVE_VALUES, ModelAdapter, has_pydantic_schema
from instructor.v2.dsl.simple_type import is_simple_type as _simple_type

T = TypeVar("T")
M = TypeVar("M", bound=BaseModel)
_P = TypeVar("_P", bound=Model | None)

_create_dynamic_model = cast(Callable[..., Model], create_model)


def is_typed_dict(cls: Any) -> bool:
    return is_typeddict(get_origin(cls) or cls)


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
        if not info.round_trip:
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


def _typed_dict_to_model(typed_dict: Any) -> Model:
    """Bind generic arguments before compiling fields and checking cached revisions."""
    origin = get_origin(typed_dict) or typed_dict
    hints = origin.__annotations__.copy()
    if any(type(field) is not type for field in hints.values()):
        hints = get_type_hints(origin, include_extras=True)
    if args := get_args(typed_dict):
        bindings = dict(zip(origin.__parameters__, args, strict=True))
        for name, hint in hints.items():
            if isinstance(hint, TypeVar):
                hints[name] = bindings.get(hint, hint)
            elif params := getattr(hint, "__parameters__", ()):
                hints[name] = hint[tuple(bindings.get(p, p) for p in params)]
    required = origin.__required_keys__
    if origin.__total__:
        required = required.union(hints.keys() - origin.__optional_keys__)
    shape = origin.__name__, required
    revisions: list[object] = [origin]
    types = tuple(_alias_key(field, revisions) for field in hints.values())
    key = None if None in types else (id(origin), shape, tuple(hints), types)
    return _typed_models.cached(key, (shape, hints), revisions)


def _compile_typed_dict(spec: tuple[tuple[str, frozenset[str]], dict[str, Any]]) -> Model:
    (title, required), annotations = spec
    reserved = set(dir(_TypedDictModel))
    fields: dict[str, tuple[Any, Any]] = {}

    for name, annotation in annotations.items():
        is_required = name in required
        metadata: list[Any] = []
        while (annotation_origin := get_origin(annotation)) in (Required, NotRequired, ReadOnly, Annotated):
            if annotation_origin in (Required, NotRequired):
                is_required = annotation_origin is Required
            elif annotation_origin is Annotated:
                metadata = [*get_args(annotation)[1:], *metadata]
            annotation = get_args(annotation)[0]

        if metadata:
            annotation = Annotated[(annotation, *metadata)]
        field_name = name
        default: Any = ... if is_required else None
        if name.startswith("_") or name in reserved:
            # Keep the original wire key as an alias without shadowing model methods.
            field_name = f"field{name}" if name.startswith("_") else f"field_{name}"
            while field_name in annotations or field_name in fields or field_name in reserved:
                field_name += "_"
            default = Field(default=default, alias=name)
        fields[field_name] = (annotation, default)

    # A field named "get" was a readable attribute in 1.x.
    base = _TypedDictModel if "get" in fields else _RecordLookup
    model = _create_dynamic_model(title, __base__=base, **fields)
    cast(type[_TypedDictModel], model)._key_names = dict(zip(annotations, fields, strict=True))
    return model


def is_simple_type(typehint: TypeForm[Any]) -> bool:
    return _simple_type(typehint)


def _structured_item(hint: Any) -> Any:
    """Return the task model for a structured item or union of structured items."""
    if is_model(hint):
        return hint
    if is_typed_dict(hint):
        return _typed_dict_to_model(hint)
    if get_origin(hint) in UNION_ORIGINS:
        members = tuple(map(_structured_item, get_args(hint)))
        if None not in members:
            return reduce(or_, members)
    return None


_typed_models = _ModelCache(_compile_typed_dict)
_adapters = _ModelCache(ModelAdapter.__class_getitem__)
_iterables = _ModelCache(IterableModel)


def _annotation_model(hint: Any) -> Model:
    if is_typed_dict(hint):
        return _typed_dict_to_model(hint)
    sequence = get_origin(hint) in (Iterable, list)
    args = get_args(hint)
    if sequence and args and (item := _structured_item(args[0])) is not None:
        return _iterables.resolve(item)
    if is_simple_type(hint):
        return _adapters.resolve(hint)
    if not sequence:
        return response_schema(hint)
    if not args or args[0] is None:
        raise ValueError("response_model must be parameterized, e.g. list[User] or Iterable[User]")
    item = args[0]
    if get_origin(item) is Annotated and (base := _structured_item(get_args(item)[0])) is not None:
        item = Annotated[(base, *get_args(item)[1:])]
    elif is_simple_type(item):
        if item not in _NATIVE_VALUES and not is_dataclass(get_origin(item) or item):
            item = _adapters.resolve(item)
    elif isinstance(item, type) and not has_pydantic_schema(item):
        raise TypeError(f"response_model iterable elements must have a Pydantic validation schema; got {item!r}")
    return _iterables.resolve(item)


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
    if not isinstance(model, type) or ResponseSchema not in model.__mro__:
        model = response_schema(model)
    reject_async_validators(model)
    return model


def _ensure_schema(model: _P) -> _P:
    """Accommodate direct handler calls without rescanning a prepared request."""
    if model is None or ResponseSchema in getattr(model, "__mro__", ()):
        return model
    return cast("_P", prepare_response_model(model))
