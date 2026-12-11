# --------------------------------------------------------------------------------
# The following code is adapted from a comment on GitHub in the pydantic/pydantic repository by silviumarcu.
# Source: https://github.com/pydantic/pydantic/issues/6381#issuecomment-1831607091
#
# This code is used in accordance with the repository's license, and this reference
# serves as an acknowledgment of the original author's contribution to this project.
# --------------------------------------------------------------------------------

from __future__ import annotations

import re
import types
import warnings
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Generator, Iterable, Mapping
from contextlib import suppress
from contextvars import ContextVar
from copy import deepcopy
from functools import lru_cache, partial, reduce
from inspect import Parameter, signature
from io import StringIO
from itertools import repeat
from operator import or_
from typing import Any, Generic, NoReturn, Optional, TypeVar, cast, get_args, get_origin

from jiter import from_json
from pydantic import AliasChoices, AliasPath, BaseModel, ValidationError, create_model
from pydantic.fields import FieldInfo
from pydantic_core import SchemaValidator, core_schema

from instructor.v2.core.errors import IncompleteOutputException
from instructor.v2.core.function_calls import _ModelCache
from instructor.v2.core.protocols import Model, Payload
from instructor.v2.core.utils import UNION_ORIGINS, _per_revision, is_model
from instructor.v2.dsl import _stream
from instructor.v2.dsl._stream import _ToolCallStart
from instructor.v2.dsl.json_tracker import JsonCompleteness, _location, _parse_prefix
from instructor.v2.dsl.json_tracker import is_json_complete as is_json_complete

T_Model = TypeVar("T_Model", bound=BaseModel)

UNION_TYPE = types.UnionType


def _non_null(annotation: Any) -> Any:
    if get_origin(annotation) in UNION_ORIGINS:
        members = [x for x in get_args(annotation) if x is not type(None)]
        if len(members) == 1:
            return members[0]
    return annotation


def _unwrap_optional_base_model(annotation: Any) -> type[BaseModel] | None:
    model = _non_null(annotation)
    return model if is_model(model) else None


class MakeFieldsOptional:
    pass


class PartialLiteralMixin:
    """Deprecated. Unfinished fields can hold partial Literal and Enum values."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if PartialLiteralMixin not in cls.__bases__:
            return  # Building derived Pydantic models does not introduce another use of the mixin.
        warnings.warn(
            "PartialLiteralMixin is deprecated and no longer necessary. "
            "Completeness-based validation now handles Literal and Enum types "
            "automatically during streaming. You can safely remove this mixin.",
            DeprecationWarning,
            stacklevel=2,
        )


_C0 = re.compile(r"[\x00-\x1F]")


def remove_control_chars(s: str) -> str:
    """Remove raw C0 characters that can make streamed JSON invalid."""
    return _C0.sub("", s)


class _JsonControlCharSanitizer:
    """Repair controls with lexical state that survives split escape sequences."""

    _in_string = False
    _escaped = False

    def __call__(self, chunk: str) -> str:
        if "\\" not in chunk and chunk.isprintable():
            if '"' in chunk and chunk.count('"', self._escaped) % 2:
                self._in_string = not self._in_string
            if chunk:
                self._escaped = False
            return chunk

        # Removal may join a backslash and quote. Only repaired text consumes an escape.
        result = []
        for char in remove_control_chars(chunk):
            if self._escaped:
                self._escaped = False
            elif char == '"':
                self._in_string = not self._in_string
            elif char == "\\":
                self._escaped = self._in_string
            elif not self._in_string and "\x7f" <= char <= "\x9f":
                continue
            result.append(char)
        return "".join(result)


# A partial snapshot must never reuse the completed model's validator (Pydantic Core 2.50+).
_SNAPSHOT: Payload = {"_use_prebuilt": False} if "_use_prebuilt" in signature(SchemaValidator).parameters else {}
_VALIDATION_OPTIONS = {"context", "strict", "extra", "from_attributes", "by_alias", "by_name"}


def process_potential_object(
    potential_object: str, partial_mode: Any, partial_model: type[T_Model], **kwargs: Any
) -> T_Model:
    """Validate complete documents, deferring validation of open children."""
    return _PartialStream(partial_model, kwargs).parse(potential_object, partial_mode)


def _scalar_constructor(model: type[T_Model]) -> Callable[[Payload], T_Model] | None:
    """Use unvalidated snapshots only for plain required fields without construction hooks."""
    if (
        model.model_config.get("extra") == "allow"
        or model.model_post_init is not BaseModel.model_post_init
        or getattr(model.model_construct, "__func__", None) is not BaseModel.model_construct.__func__
        or any(
            f.annotation not in (str, int, float, bool, bytes)
            or not f.is_required()
            or f.validation_alias is not None
            or f.alias is not None
            for f in model.model_fields.values()
        )
    ):
        return None
    return _per_revision(model, _scalar_validator).validate_python


def _scalar_validator(model: type[BaseModel]) -> SchemaValidator:
    field = core_schema.model_field(core_schema.any_schema())
    schema = core_schema.model_fields_schema(dict.fromkeys(model.model_fields, field))
    return SchemaValidator(core_schema.model_schema(model, schema), **_SNAPSHOT)


def _streamed_field(
    data: Payload, name: str, info: FieldInfo, last: str | None, paths: set[str]
) -> tuple[Any, str, bool | None] | None:
    """Resolve aliases in declared order. Only the last child of an open container can be open."""
    alias = info.validation_alias
    if alias is None:
        return (data[name], name, name != last) if name in data else None
    choices = alias.choices if isinstance(alias, AliasChoices) else [alias]
    for key in (*choices, name):
        if isinstance(key, str) and key in data:
            return data[key], key, key != last
        if isinstance(key, AliasPath) and (found := _location(data, key.path, last is None)):
            value, path, closed = found
            # A completed literal key can share this spelling with an open alias.
            return value, str(key.path[0]), False if path not in paths else True if closed else None

    return None


def _get_partial_default(field: FieldInfo) -> Any:
    factory = field.default_factory
    if factory is None:
        return field.get_default()
    if factory not in (list, dict, tuple, set):
        # Defer factories requiring validated data, including on Pydantic 2.10.
        with suppress(TypeError, ValueError):
            (arg,) = signature(factory).parameters.values()
            if arg.default is Parameter.empty and arg.kind in (arg.POSITIONAL_ONLY, arg.POSITIONAL_OR_KEYWORD):
                return None
    return cast(Callable[[], Any], factory)()


def _build_partial_object(data: Any, model: Model, tracker: JsonCompleteness, path: str, **kwargs: Any) -> Any:
    complete = tracker.is_path_complete(path) if path else tracker.document_complete
    return _construct(data, model, kwargs, complete)


def _construct(data: Any, model: Model, options: Payload, complete: bool, parents: tuple[type, ...] = ()) -> Any:
    if not isinstance(data, dict):
        return data
    result: Payload = {}
    consumed = set()
    fields = model.model_fields
    paths: set[str] = set()
    if any(isinstance(f.validation_alias, (AliasPath, AliasChoices)) for f in fields.values()):
        # A nested validator can add a value targeted by another field's AliasPath.
        # Freeze completeness before any callbacks modify the parsed input.
        tracker = JsonCompleteness()
        tracker._walk(data, "", complete)
        paths = tracker.get_complete_paths()
    last = None if complete else next(reversed(data), None)
    missing = []
    for name, field in fields.items():
        match = _streamed_field(data, name, field, last, paths)
        if match is not None:
            value, key, closed = match
            consumed.add(key)
            result[name] = _value(value, field.annotation, options, closed)
        else:
            missing.append((name, field))
    for name, field in missing:
        if not field.is_required():
            result[name] = _get_partial_default(field)
        elif is_model(child := field.annotation) and child not in (model, *parents):
            result[name] = _construct({}, child, options, False, (*parents, model))
        else:
            result[name] = None

    instance = model.model_construct(**result)
    # model_construct reinterprets aliases. Restore overlapping field names.
    instance.__dict__.update(result)
    if instance.__pydantic_extra__ is not None:
        extras = instance.__pydantic_extra__
        extras.clear()
        extras.update((key, value) for key, value in data.items() if key not in consumed)
    return instance


def _value(value: Any, annotation: Any, options: Payload, complete: bool | None) -> Any:
    if complete is None:
        # Ambiguous AliasPath values may already validate. Defer failures until closure.
        try:
            return _value(value, annotation, options, True)
        except ValidationError:
            complete = False
    if value is None or annotation in (str, int, float, bool, bytes, Any):
        return value
    annotation = _non_null(annotation)
    if is_model(annotation):
        return (
            annotation.model_validate(value, **options) if complete else _construct(value, annotation, options, False)
        )
    origin, args = get_origin(annotation), get_args(annotation)
    if args and origin in (list, tuple) and isinstance(value, (list, origin)):
        hints = repeat(args[0]) if origin is list or args[-1] is Ellipsis else iter(args)
        last = len(value) - 1
        return origin(_value(v, next(hints, Any), options, complete or i < last) for i, v in enumerate(value))
    if len(args) == 2 and isinstance(value, dict) and isinstance(origin, type) and issubclass(origin, Mapping):
        last = next(reversed(value), None)
        return {k: _value(v, args[1], options, complete or k != last) for k, v in value.items()}
    return value


_compiler: ContextVar[_PartialFields | None] = ContextVar("partial_compiler", default=None)


class _PartialFields:
    """Compile each child once. Back-edges to an active child retain the original model."""

    def __init__(self, optional: bool):
        self.optional = optional
        self.models: dict[Model, Model] = {}

    def wrap(self, hint: Any) -> Any:
        if (origin := get_origin(hint)) is not None:
            children = get_args(hint)
            wrapped = tuple(map(self.wrap, children))
            if all(a is b for a, b in zip(children, wrapped, strict=True)):
                return hint
            return reduce(or_, wrapped) if origin is UNION_TYPE else origin[wrapped]
        if not is_model(hint):
            return hint
        if hint not in self.models:
            self.models[hint] = hint
            token = _compiler.set(self)
            try:
                self.models[hint] = _make_partial_type(hint, make_fields_optional=self.optional)
            finally:
                _compiler.reset(token)
        return self.models[hint]

    def field(self, field: FieldInfo) -> tuple[Any, FieldInfo]:
        info = deepcopy(field)
        hint = self.wrap(field.annotation)
        if self.optional:
            hint = cast(Any, Optional)[hint]
            info.default = {} if is_model(field.annotation) else None
            info.default_factory = None
        info.annotation = hint
        return hint, info


def _make_field_optional(field: FieldInfo) -> tuple[Any, FieldInfo]:
    return _PartialFields(True).field(field)


def _snapshot_interval(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("snapshot_interval must be a positive integer")
    return value


def _escape(fragment: str) -> str:
    """One character can finish a pending escape or extend it, never both."""
    return from_json(('"' + fragment).encode(), partial_mode="trailing-strings")


class _PartialStream(Generic[T_Model]):
    """Own the lexical state and validate each complete snapshot once."""

    def __init__(self, model: type[T_Model], kwargs: Payload) -> None:
        self.original: type[T_Model] | None = getattr(model, "_original_model", None)
        self.model = self.original or model
        self.build = _scalar_constructor(self.model)
        self.escape = lru_cache(64)(_escape)  # Bound split escapes to this response only.
        self.empty = dict.fromkeys(self.model.model_fields)
        self.tail: tuple[str, Payload, str] | None = None
        self.interval = _snapshot_interval(
            kwargs.pop("snapshot_interval", getattr(model, "__instructor_snapshot_interval__", 1))
        )
        self.pending: list[str] = []
        self.first = True
        self.kwargs = {k: v for k, v in kwargs.items() if k in _VALIDATION_OPTIONS}
        self.buffer = StringIO()
        self.sanitize = _JsonControlCharSanitizer()

    def _sample(self, chunk: object) -> Generator[T_Model]:
        if chunk is None:
            return
        if not isinstance(chunk, str):
            try:
                chunk = str(chunk)
            except Exception:
                return
        if isinstance(chunk, _ToolCallStart):
            yield from self.flush()
            self.buffer = StringIO()
            self.tail = None
            self.sanitize = _JsonControlCharSanitizer()
            self.first = True
        if self.interval > 1:
            if not self.first:
                self.pending.append(chunk)
                if len(self.pending) == self.interval:
                    yield from self.flush()
                return
            self.first = False
        yield self._snapshot(chunk)

    def _snapshot(self, chunk: str) -> T_Model:
        if self.tail and self.build:
            key, fields, pending = self.tail
            if not pending and '"' not in chunk and "\\" not in chunk and chunk.isprintable():
                self.buffer.write(chunk)
                fields[key] += chunk
                return self.build(fields)
            # While the value is open, a successful decode proves the fragment
            # contains no unescaped quote or raw control. Keep the original wire text.
            if (pending or "\\" in chunk) and chunk.isprintable():
                fragment = pending + chunk
                try:
                    suffix = self.escape(fragment) if len(chunk) == 1 else from_json(f'"{fragment}"'.encode())
                except ValueError:
                    pass  # The chunk spans a field boundary or this parser drops split escapes.
                else:
                    self.buffer.write(chunk)
                    fields[key] += suffix
                    self.tail = key, fields, "" if suffix else fragment
                    return self.build(fields)
            self.sanitize._escaped = pending.endswith("\\")
            self.tail = None
        self.buffer.write(self.sanitize(chunk))
        text = self.buffer.getvalue()
        if self.build and self.sanitize._in_string and '"' in chunk:
            # Only a top-level string value can end an object this way. Reject
            # duplicates so key order identifies it, and never share mutable values.
            try:
                values = from_json((text + '"}').encode(), catch_duplicate_keys=True)
            except ValueError:
                return self.parse(text)
            if all(not isinstance(value, (dict, list)) for value in values.values()):
                key = next(reversed(values))
                fields = self.empty | values
                self.tail = key, fields, ""
                return self.build(fields)
        return self.parse(text)

    def parse(self, text: str, mode: Any = "trailing-strings") -> T_Model:
        data, complete = _parse_prefix(text, mode)
        if complete and self.original is not None:
            return self.original.model_validate(data, **self.kwargs)
        if self.build and isinstance(data, dict):
            return self.build(self.empty | data)
        return _construct(data, self.model, self.kwargs, complete)

    def flush(self) -> Generator[T_Model]:
        if self.pending:
            chunk = "".join(self.pending)
            self.pending.clear()
            yield self._snapshot(chunk)


def _start(cls: type[PartialBase[T_Model]], options: Payload) -> _PartialStream[T_Model]:
    model = cast(type[T_Model], cls) if hasattr(cls, "_original_model") else cls.get_partial_model()
    return _PartialStream(model, options)


class PartialBase(_stream.Extract[T_Model]):
    _parser_name = "model_from_chunks"

    @classmethod
    def get_partial_model(cls) -> type[T_Model]:
        """Return a partial model for holding incomplete streaming data."""
        assert issubclass(cls, BaseModel), f"{cls.__name__} must be a subclass of BaseModel"

        return cast(type[T_Model], _optional_models.resolve(cls))

    @classmethod
    def model_from_chunks(cls, json_chunks: Iterable[object], **kwargs: Any) -> Generator[T_Model]:
        stream = _start(cls, kwargs)
        try:
            for chunk in json_chunks:
                if type(chunk) is str and stream.interval == 1:
                    yield stream._snapshot(chunk)
                else:
                    yield from stream._sample(chunk)
        except IncompleteOutputException:
            yield from stream.flush()
            raise
        yield from stream.flush()

    @classmethod
    async def model_from_chunks_async(
        cls, json_chunks: AsyncIterable[object], **kwargs: Any
    ) -> AsyncGenerator[T_Model]:
        stream = _start(cls, kwargs)
        try:
            async for chunk in json_chunks:
                if type(chunk) is str and stream.interval == 1:
                    yield stream._snapshot(chunk)
                else:
                    for snapshot in stream._sample(chunk):
                        yield snapshot
        except IncompleteOutputException:
            for snapshot in stream.flush():
                yield snapshot
            raise
        for snapshot in stream.flush():
            yield snapshot


class _PartialFactory(type):
    def __getitem__(
        cls, wrapped_class: type[T_Model] | tuple[type[T_Model], type[MakeFieldsOptional]]
    ) -> type[T_Model]:
        if isinstance(wrapped_class, tuple):
            model, _ = wrapped_class
            return _make_partial_type(model, make_fields_optional=True)
        return _make_partial_type(wrapped_class)


class Partial(metaclass=_PartialFactory):
    """Partial[Model] adds streaming support while retaining Model's fields and type."""

    __class_getitem__ = classmethod(_PartialFactory.__getitem__)

    def __new__(cls, *args: object, **kwargs: object) -> NoReturn:  # noqa: ARG004
        raise TypeError("Cannot instantiate abstract Partial class.")

    def __init_subclass__(cls, *args: object, **kwargs: object) -> NoReturn:
        raise TypeError(f"Cannot subclass {cls.__module__}.Partial")


def _make_partial_type(annotation: type[T_Model], *, make_fields_optional: bool = False) -> type[T_Model]:
    compiler = _compiler.get()
    if compiler is None or compiler.optional != make_fields_optional:
        compiler = _PartialFields(make_fields_optional)
    fields: Payload = {key: compiler.field(info) for key, info in annotation.model_fields.items()}
    name = annotation.__name__
    model: Any = create_model(
        name if name.startswith("Partial") else f"Partial{name}",
        __base__=annotation if issubclass(annotation, PartialBase) else (annotation, PartialBase),
        __module__=annotation.__module__,
        **fields,
    )
    model._original_model = getattr(annotation, "_original_model", annotation)
    return model


_partials = _ModelCache(_make_partial_type)
_optional_models = _ModelCache(partial(_make_partial_type, make_fields_optional=True))
