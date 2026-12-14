# Adapted from silviumarcu's example under the Pydantic repository license.
# https://github.com/pydantic/pydantic/issues/6381#issuecomment-1831607091

from __future__ import annotations

import re
import types
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Generator, Iterable, Mapping
from contextlib import suppress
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
from typing_extensions import deprecated

from instructor._deprecations import warn_deprecated
from instructor.v2.core.errors import IncompleteOutputException
from instructor.v2.core.function_calls import _ModelCache
from instructor.v2.core.json import _checked_size, _Delimiters
from instructor.v2.core.protocols import Model, Payload
from instructor.v2.core.utils import UNION_ORIGINS, _per_revision, is_model
from instructor.v2.dsl import _stream
from instructor.v2.dsl._stream import _ToolCallStart
from instructor.v2.dsl.json_tracker import JsonCompleteness, _location, _open_key, _parse_prefix
from instructor.v2.dsl.json_tracker import is_json_complete as is_json_complete

T_Model = TypeVar("T_Model", bound=BaseModel)

UNION_TYPE = types.UnionType


class MakeFieldsOptional:
    pass


@deprecated(
    "PartialLiteralMixin is deprecated. Partial already supports incomplete Literal and Enum fields.", category=None
)
class PartialLiteralMixin:
    """Deprecated. Unfinished fields can hold partial Literal and Enum values."""

    __deprecated__: str

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # Warn at the declaration, once, even when Pydantic derives more models.
        if PartialLiteralMixin in cls.__bases__:  # ty: ignore[deprecated]
            warn_deprecated(cls.__deprecated__)


_C0 = re.compile(r"[\x00-\x1F]")


def remove_control_chars(s: str) -> str:
    """Remove raw C0 characters that can make streamed JSON invalid."""
    return _C0.sub("", s)


class _JsonControlCharSanitizer(_Delimiters):
    """Repair controls with lexical state that survives split escape sequences."""

    def __call__(self, chunk: str) -> str:
        if chunk and "\\" not in chunk and chunk.isprintable():
            self.quoted ^= chunk.count('"', self.escaped) % 2 == 1
            self.escaped = False
            return chunk

        # Removal may join a backslash and quote. Only repaired text consumes an escape.
        result = []
        for char in remove_control_chars(chunk):
            if not self.quoted and "\x7f" <= char <= "\x9f":
                continue
            self._quote(char)
            result.append(char)
        return "".join(result)


# A partial snapshot must never reuse the completed model's validator (Pydantic Core 2.50+).
_SNAPSHOT: Payload = {"_use_prebuilt": False} if "_use_prebuilt" in signature(SchemaValidator).parameters else {}
_SCALARS = (str, int, float, bool, bytes)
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
            f.annotation not in _SCALARS or not f.is_required() or f.validation_alias is not None or f.alias is not None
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
    aliases = alias.choices if isinstance(alias, AliasChoices) else (alias,)
    for key in (*aliases, name):
        match key:
            case str() if key in data:
                return data[key], key, key != last
            case AliasPath(path=parts) if found := _location(data, parts, last is None):
                value, path, closed = found
                # A closed literal key can share an open path's spelling (ambiguous = None).
                complete = path in paths and (closed or None)
                return value, str(parts[0]), complete
    return None


def _get_partial_default(field: FieldInfo, options: Payload, parents: tuple[type, ...]) -> Any:
    factory = field.default_factory
    match factory:
        case None if not field.is_required():
            return field.get_default()
        case None if is_model(child := field.annotation) and child not in parents:
            return _construct({}, child, options, False, parents)
        case None:
            return None
        case _ if factory in (list, dict, tuple, set):
            return cast(Callable[[], Any], factory)()
    # Defer factories requiring validated data, including on Pydantic 2.10.
    with suppress(TypeError, ValueError):
        (arg,) = signature(factory).parameters.values()
        if arg.default is Parameter.empty and arg.kind in (arg.POSITIONAL_ONLY, arg.POSITIONAL_OR_KEYWORD):
            return None
    return cast(Callable[[], Any], factory)()


def _closed_paths(data: Payload, fields: dict[str, FieldInfo], complete: bool) -> set[str]:
    """Freeze alias completeness before child validators can mutate their input."""
    if any(
        f.annotation not in _SCALARS and isinstance(f.validation_alias, (AliasPath, AliasChoices))
        for f in fields.values()
    ):
        tracker = JsonCompleteness()
        tracker._walk(data, "", complete)
        return tracker.get_complete_paths()
    return set()


def _construct(data: Any, model: Model, options: Payload, complete: bool, parents: tuple[type, ...] = ()) -> Any:
    if not isinstance(data, dict):
        return data
    result: Payload = {}
    consumed = set()
    fields = model.model_fields
    paths = _closed_paths(data, fields, complete)
    last = _open_key(data, complete)
    missing = []
    for name, field in fields.items():
        if not (match := _streamed_field(data, name, field, last, paths)):
            missing.append((name, field))
            continue
        value, key, closed = match
        consumed.add(key)
        result[name] = _value(value, field.annotation, options, closed)
    # Resolve defaults only after processing all streamed fields.
    result.update((name, _get_partial_default(field, options, (*parents, model))) for name, field in missing)
    instance = model.model_construct(**result)
    # model_construct reinterprets aliases. Restore overlapping field names.
    instance.__dict__.update(result)
    if (extras := instance.__pydantic_extra__) is not None:
        extras.clear()
        extras.update((key, value) for key, value in data.items() if key not in consumed)
    return instance


def _value(value: Any, annotation: Any, options: Payload, complete: bool | None) -> Any:
    if value is None or annotation in _SCALARS or annotation is Any:
        return value
    if complete is None:
        # Ambiguous AliasPath values may already validate. Defer failures until closure.
        with suppress(ValidationError):
            return _value(value, annotation, options, True)
        complete = False
    if not is_model(annotation):
        return _collection(value, annotation, options, complete)
    if complete:
        return annotation.model_validate(value, **options)
    return _construct(value, annotation, options, False)


def _collection(value: Any, annotation: Any, options: Payload, complete: bool) -> Any:
    """Only the trailing item of a collection might still be open."""
    origin, args = get_origin(annotation), get_args(annotation)
    match value, args:
        case _, ((types.NoneType, child) | (child, types.NoneType)) if origin in UNION_ORIGINS:
            return _value(value, child, options, complete)
        case dict(), (_, item) if isinstance(origin, type) and issubclass(origin, Mapping):
            key = _open_key(value, complete)
            return {k: _value(v, item, options, k != key) for k, v in value.items()}
        case list(), (item, *_) if origin is list:
            hints = repeat(item)
        case list() | tuple(), (item, *_) if origin is tuple:
            hints = repeat(item) if args[-1] is Ellipsis else iter(args)
        case _:
            return value
    last = None if complete else len(value) - 1
    return origin(_value(v, next(hints, Any), options, i != last) for i, v in enumerate(value))


class _PartialFields:
    """Compile each child once. Back-edges to an active child retain the original model."""

    def __init__(self, optional: bool):
        self.optional = optional
        self.models: dict[Model, Model] = {}

    def wrap(self, hint: Any) -> Any:
        if is_model(hint):
            if hint not in self.models:
                self.models[hint] = hint
                self.models[hint] = self.build(hint)
            return self.models[hint]
        children = get_args(hint)
        wrapped = tuple(map(self.wrap, children))
        if all(a is b for a, b in zip(children, wrapped, strict=True)):
            return hint
        origin = get_origin(hint)
        return reduce(or_, wrapped) if origin is UNION_TYPE else origin[wrapped]

    def build(self, annotation: type[T_Model]) -> type[T_Model]:
        fields: Payload = {key: self.field(info) for key, info in annotation.model_fields.items()}
        name = annotation.__name__
        model: Any = create_model(
            name if name.startswith("Partial") else f"Partial{name}",
            __base__=annotation if issubclass(annotation, PartialBase) else (annotation, PartialBase),
            __module__=annotation.__module__,
            **fields,
        )
        model._original_model = getattr(annotation, "_original_model", annotation)
        return model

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


def _escape(fragment: str, closed: bool) -> tuple[str, str] | None:
    """Allow an unfinished escape for one-character deltas. Validate longer suffixes in full."""
    try:
        if closed:
            return from_json(f'"{fragment}"'.encode()), ""
        suffix = from_json(('"' + fragment).encode(), partial_mode="trailing-strings")
        return suffix, "" if suffix else fragment
    except ValueError:
        return None  # Report failures against the full document.


class _PartialStream(Generic[T_Model]):
    """Own the lexical state and validate each complete snapshot once."""

    def __init__(self, model: type[T_Model], kwargs: Payload) -> None:
        self.original: type[T_Model] | None = getattr(model, "_original_model", None)
        self.model = self.original or model
        self.build = _scalar_constructor(self.model)
        self.escape = lru_cache(64)(_escape)  # Bound split escapes to this response only.
        self.empty = dict.fromkeys(self.model.model_fields)
        interval = getattr(model, "__instructor_snapshot_interval__", 1)
        self.interval = _snapshot_interval(kwargs.pop("snapshot_interval", interval))
        self.kwargs = {k: v for k, v in kwargs.items() if k in _VALIDATION_OPTIONS}
        self.pending: list[str] = []
        self.size = 0  # The limit applies across all tool calls.
        self._start_document()

    def _start_document(self) -> None:
        self.tail: tuple[str, Payload, str] | None = None
        self.next_size = 0
        self.buffer = StringIO()
        self.sanitize = _JsonControlCharSanitizer()

    def _prepare_chunk(self, chunk: object) -> Generator[T_Model]:
        if chunk is None:
            return
        if isinstance(chunk, _ToolCallStart):
            yield from self.finish()
            self._start_document()
        try:
            text = str.__str__(chunk) if isinstance(chunk, str) else str(chunk)
        except Exception:
            return
        yield from self.feed(text)

    def feed(self, chunk: object) -> Iterable[T_Model]:
        if type(chunk) is not str:
            return self._prepare_chunk(chunk)
        if not chunk:
            return ()
        self.size = _checked_size(self.size + len(chunk))
        if self.next_size and (self.size < self.next_size or len(self.pending) + 1 < self.interval):
            self.pending.append(chunk)
            return ()
        return self.finish(chunk)

    def finish(self, chunk: str = "") -> tuple[T_Model, ...]:
        if self.pending:
            self.pending.append(chunk)
            chunk = "".join(self.pending)
            self.pending.clear()
        if not chunk:
            return ()
        # Geometric growth bounds repeated parsing of long prefixes, even with one-character chunks.
        self.next_size = self.size + (self.size // 64 if self.size >= 8192 else 0)
        return (self._snapshot(chunk),)

    def _snapshot(self, chunk: str) -> T_Model:
        if not self.tail or not self.build or not chunk.isprintable():
            return self._append(chunk)
        key, fields, pending = self.tail
        suffix = chunk
        if "\\" in (fragment := pending + chunk):
            if (decoded := self.escape(fragment, len(chunk) > 1)) is None:
                return self._append(chunk)
            suffix, pending = decoded
            self.tail = key, fields, pending
        elif '"' in chunk:
            return self._append(chunk)
        self.buffer.write(chunk)
        fields[key] += suffix
        return self.build(fields)

    def _append(self, chunk: str) -> T_Model:
        if self.tail:
            self.sanitize.escaped = self.tail[2].endswith("\\")
            self.tail = None
        self.buffer.write(self.sanitize(chunk))
        text = self.buffer.getvalue()
        if not self.build or not self.sanitize.quoted or '"' not in chunk:
            return self.parse(text)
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
            yield from _stream.decode(json_chunks, stream)
        except IncompleteOutputException:
            yield from stream.finish()
            raise

    @classmethod
    async def model_from_chunks_async(
        cls, json_chunks: AsyncIterable[object], **kwargs: Any
    ) -> AsyncGenerator[T_Model]:
        stream = _start(cls, kwargs)
        try:
            async for snapshot in _stream.decode_async(json_chunks, stream):
                yield snapshot
        except IncompleteOutputException:
            for snapshot in stream.finish():
                yield snapshot
            raise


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
    return _PartialFields(make_fields_optional).build(annotation)


_partials = _ModelCache(_make_partial_type)
_optional_models = _ModelCache(partial(_make_partial_type, make_fields_optional=True))
