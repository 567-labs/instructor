# --------------------------------------------------------------------------------
# The following code is adapted from a comment on GitHub in the pydantic/pydantic repository by silviumarcu.
# Source: https://github.com/pydantic/pydantic/issues/6381#issuecomment-1831607091
#
# This code is used in accordance with the repository's license, and this reference
# serves as an acknowledgment of the original author's contribution to this project.
# --------------------------------------------------------------------------------

from __future__ import annotations

import json
import re
import types
import warnings
from collections.abc import AsyncGenerator, Callable, Generator, Iterable, Mapping
from contextvars import ContextVar
from copy import deepcopy
from functools import cache
from functools import reduce
from inspect import Parameter, signature
from operator import or_
from typing import (  # noqa: UP035
    Any,
    Generic,
    NoReturn,
    Optional,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
)

from jiter import from_json
from pydantic import AliasChoices, AliasPath, BaseModel, create_model
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from instructor.v2.dsl.json_tracker import JsonCompleteness, is_json_complete

T_Model = TypeVar("T_Model", bound=BaseModel)

UNION_TYPE = getattr(types, "UnionType", None)
UNION_ORIGINS = (Union, UNION_TYPE) if UNION_TYPE is not None else (Union,)

# Track models currently being processed to prevent infinite recursion
# with self-referential models (e.g., TreeNode with children: List["TreeNode"]).
# Each top-level partial-model construction receives an isolated guard.
_processing_models: ContextVar[set[type] | None] = ContextVar(
    "processing_models", default=None
)


def _validate_parsed_json(
    model: type[BaseModel], parsed: Any, **kwargs: Any
) -> BaseModel:
    """Validate already-parsed JSON data with JSON-mode semantics.

    ``model_validate(..., strict=True)`` applies Python-mode strictness, which
    rejects the JSON-typed strings that LLMs must emit for ``Enum``, ``date``,
    ``Decimal``, ``UUID``, ``tuple`` and ``set`` fields. Re-serialising and
    using ``model_validate_json`` matches how the other handlers validate.
    ``from_attributes`` has no meaning for JSON input, so it is not forwarded.
    """
    kwargs.pop("from_attributes", None)
    return model.model_validate_json(json.dumps(parsed), **kwargs)


def _unwrap_optional_base_model(annotation: Any) -> type[BaseModel] | None:
    """Return the BaseModel subclass for a type annotation, unwrapping Optional[T].

    Handles:
    - Direct BaseModel subclass  →  returns it as-is
    - ``Optional[T]`` / ``Union[T, None]`` where T is a BaseModel  →  returns T
    - Arbitrary ``Union`` with multiple non-None args  →  returns None (ambiguous)
    - Any other annotation  →  returns None
    """
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    origin = get_origin(annotation)
    if origin in UNION_ORIGINS:
        non_none_args = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(non_none_args) == 1:
            arg = non_none_args[0]
            if isinstance(arg, type) and issubclass(arg, BaseModel):
                return arg
    return None


class MakeFieldsOptional:
    pass


class PartialLiteralMixin:
    """DEPRECATED: This mixin is no longer necessary.

    With completeness-based validation, Literal and Enum types are handled
    automatically during streaming:
    - Incomplete JSON: no validation runs, partial values are stored as-is
    - Complete JSON: full validation against original model

    You can safely remove this mixin from your models.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        warnings.warn(
            "PartialLiteralMixin is deprecated and no longer necessary. "
            "Completeness-based validation now handles Literal and Enum types "
            "automatically during streaming. You can safely remove this mixin.",
            DeprecationWarning,
            stacklevel=2,
        )


def remove_control_chars(s: str) -> str:
    """Remove raw C0 characters that can make streamed JSON invalid.

    DEL and C1 characters (U+007F–U+009F) are valid JSON string content and
    must be preserved. Escaped control characters are left unchanged.
    """
    return re.sub(r"[\x00-\x1F]", "", s)


class _JsonControlCharSanitizer:
    """Repair controls outside strings without deleting valid string content.

    Each stream owns its lexical state, including escapes split across chunks.
    This only sanitizes controls; JSON parsing and completeness stay downstream.
    """

    def __init__(self) -> None:
        self._in_string = False
        self._escaped = False

    def __call__(self, chunk: str) -> str:
        result: list[str] = []
        # C0 removal can join a backslash and quote. Track the repaired text,
        # not the raw chunk, so removed characters never consume an escape.
        for char in remove_control_chars(chunk):
            if self._in_string:
                if self._escaped:
                    self._escaped = False
                elif char == "\\":
                    self._escaped = True
                elif char == '"':
                    self._in_string = False
            elif char == '"':
                self._in_string = True
            elif "\x7f" <= char <= "\x9f":
                continue
            result.append(char)
        return "".join(result)


def process_potential_object(potential_object, partial_mode, partial_model, **kwargs):
    """Process a potential JSON object using completeness-based validation.

    - If JSON is complete (closed braces/brackets): validate against original model
    - If JSON is incomplete: build partial object using model_construct (no validation)

    Note: Pydantic v2.10+ has `experimental_allow_partial` but it doesn't support
    BaseModel constraints during partial validation (only TypedDict). If Pydantic
    adds BaseModel support in the future, this could potentially be simplified.
    See: https://docs.pydantic.dev/latest/concepts/partial_validation/
    """
    json_str = potential_object.strip()
    has_json = bool(json_str)
    json_str = json_str or "{}"
    parsed = from_json(json_str.encode(), partial_mode=partial_mode)

    tracker = JsonCompleteness()
    tracker._analyze(json_str, parsed if partial_mode == "trailing-strings" else None)

    # Get original model for validation
    original_model = getattr(partial_model, "_original_model", None)

    root_complete = tracker.is_root_complete()

    validation_kwargs = {
        key: value
        for key, value in kwargs.items()
        if key
        in {"context", "strict", "extra", "from_attributes", "by_alias", "by_name"}
    }

    if root_complete and has_json and original_model is not None:
        # Root object is complete - validate against original model
        return _validate_parsed_json(original_model, parsed, **validation_kwargs)
    # Input is incomplete or absent - build instance using model_construct (no validation)
    model_for_construct = (
        original_model if original_model is not None else partial_model
    )
    return _build_partial_object(
        parsed, model_for_construct, tracker, "", **validation_kwargs
    )


def _streamed_field(
    data: dict[str, Any], name: str, info: FieldInfo, parent: str
) -> tuple[Any, str, str] | None:
    """Find the first available input alias and its path in the raw JSON."""
    alias = info.validation_alias
    if alias is None:
        if name in data:
            return data[name], f"{parent}.{name}" if parent else name, name
        return None
    candidates = alias.choices if isinstance(alias, AliasChoices) else [alias]
    for candidate in (*candidates, name):
        if isinstance(candidate, str) and candidate in data:
            path = f"{parent}.{candidate}" if parent else candidate
            return data[candidate], path, candidate
        if isinstance(candidate, AliasPath):
            value = candidate.search_dict_for_path(data)
            if value is PydanticUndefined:
                continue
            path = parent
            container: Any = data
            for part in candidate.path:
                if isinstance(part, int):
                    index = part if part >= 0 else len(container) + part
                    path += f"[{index}]"
                else:
                    path = f"{path}.{part}" if path else part
                container = container[part]
            return value, path, str(candidate.path[0])
    return None


def _get_partial_default(field: FieldInfo) -> Any:
    factory = field.default_factory
    if factory is None:
        return field.get_default()

    # Match Pydantic's single-required-argument factory contract without relying
    # on FieldInfo.default_factory_takes_validated_data (absent in early 2.10).
    try:
        parameters = list(signature(factory).parameters.values())
    except (TypeError, ValueError):
        parameters = []
    if (
        len(parameters) == 1
        and parameters[0].kind
        in {Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD}
        and parameters[0].default is Parameter.empty
    ):
        # Partial fields are not validated yet. Let model_validate compute this
        # default once the containing object's JSON is complete.
        return None

    return cast(Callable[[], Any], factory)()


def _build_partial_object(
    data: Any,
    model: type[BaseModel],
    tracker: JsonCompleteness,
    path: str,
    **kwargs: Any,
) -> Any:
    """Build a partial object using model_construct() to skip validation.

    For each field:
    - If the field's JSON is complete AND it's a nested BaseModel: validate it
    - Otherwise: store without validation
    """
    if data is None:
        return None

    if not isinstance(data, dict):
        return data

    result: dict[str, Any] = {}

    consumed: set[str] = set()
    missing = []
    for field_name, field_info in model.model_fields.items():
        match = _streamed_field(data, field_name, field_info, path)
        if match is None:
            missing.append((field_name, field_info))
            continue
        field_value, field_path, source_key = match
        consumed.add(source_key)

        result[field_name] = _build_partial_value(
            field_value, field_info.annotation, tracker, field_path, **kwargs
        )

    # Set missing fields to None or empty nested models
    for field_name, field_info in missing:
        field_type = field_info.annotation
        if not field_info.is_required():
            result[field_name] = _get_partial_default(field_info)
        elif isinstance(field_type, type) and issubclass(field_type, BaseModel):
            result[field_name] = _build_partial_object(
                {}, field_type, tracker, "", **kwargs
            )
        else:
            result[field_name] = None

    instance = model.model_construct(**result)
    # model_construct also considers aliases. Keep the values already resolved
    # above when two fields share an input key or use another field's name.
    instance.__dict__.update(result)
    if instance.__pydantic_extra__ is not None:
        instance.__pydantic_extra__.clear()
        instance.__pydantic_extra__.update(
            {key: value for key, value in data.items() if key not in consumed}
        )
    return instance


def _build_partial_value(
    value: Any, annotation: Any, tracker: JsonCompleteness, path: str, **kwargs: Any
) -> Any:
    if value is None:
        return None
    model = _unwrap_optional_base_model(annotation)
    if model is not None:
        if tracker.is_path_complete(path):
            return _validate_parsed_json(model, value, **kwargs)
        return _build_partial_object(value, model, tracker, path, **kwargs)

    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in UNION_ORIGINS:
        non_none = [arg for arg in args if arg is not type(None)]
        if len(non_none) == 1:
            annotation = non_none[0]
            origin, args = get_origin(annotation), get_args(annotation)
    if origin is list and args and isinstance(value, list):
        return [
            _build_partial_value(item, args[0], tracker, f"{path}[{index}]", **kwargs)
            for index, item in enumerate(value)
        ]
    if origin is tuple and args and isinstance(value, (list, tuple)):
        variadic = len(args) == 2 and args[1] is Ellipsis
        return tuple(
            _build_partial_value(
                item,
                args[0] if variadic else args[index],
                tracker,
                f"{path}[{index}]",
                **kwargs,
            )
            if variadic or index < len(args)
            else item
            for index, item in enumerate(value)
        )
    if (
        isinstance(origin, type)
        and issubclass(origin, Mapping)
        and len(args) == 2
        and isinstance(value, dict)
    ):
        return {
            key: _build_partial_value(item, args[1], tracker, f"{path}.{key}", **kwargs)
            for key, item in value.items()
        }
    return value


def _process_generic_arg(
    arg: Any,
    make_fields_optional: bool = False,
) -> Any:
    if _processing_models.get() is None:
        token = _processing_models.set(set())
        try:
            return _process_generic_arg(arg, make_fields_optional=make_fields_optional)
        finally:
            _processing_models.reset(token)

    processing_models = _processing_models.get()
    assert processing_models is not None
    arg_origin = get_origin(arg)

    if arg_origin is not None:
        # Handle any nested generic type (Union, List, Dict, etc.)
        nested_args = get_args(arg)
        modified_nested_args = tuple(
            _process_generic_arg(
                t,
                make_fields_optional=make_fields_optional,
            )
            for t in nested_args
        )
        # Special handling for Union types (types.UnionType isn't subscriptable)
        if arg_origin in UNION_ORIGINS:
            return _subscript_type(Union, modified_nested_args)

        return arg_origin[modified_nested_args]
    if isinstance(arg, type) and issubclass(arg, BaseModel):
        # Prevent infinite recursion for self-referential models
        if arg in processing_models:
            return arg  # Already processing this model, return unwrapped
        processing_models.add(arg)
        try:
            return (
                _make_partial_type(arg, make_fields_optional=True)
                if make_fields_optional
                else Partial[arg]
            )
        finally:
            processing_models.discard(arg)
    else:
        return arg


def _subscript_type(origin: Any, args: Any) -> Any:
    """Construct a runtime typing object from dynamically discovered arguments."""
    return origin[args]


def _make_optional_type(annotation: Any) -> Any:
    return _subscript_type(Optional, annotation)


def _make_partial_type(
    annotation: type[BaseModel], *, make_fields_optional: bool = False
) -> type[BaseModel]:
    key = (annotation, MakeFieldsOptional) if make_fields_optional else annotation
    return Partial.__class_getitem__(key)


def _make_field_optional(
    field: FieldInfo,
) -> tuple[Any, FieldInfo]:
    tmp_field = deepcopy(field)

    annotation = field.annotation

    # Handle generics (like List, Dict, Union, Literal, etc.)
    if get_origin(annotation) is not None:
        # Get the generic base (like List, Dict) and its arguments (like User in List[User])
        generic_base = get_origin(annotation)
        generic_args = get_args(annotation)

        modified_args = tuple(
            _process_generic_arg(arg, make_fields_optional=True) for arg in generic_args
        )

        # Reconstruct the generic type with modified arguments
        if generic_base is UNION_TYPE:
            tmp_field.annotation = _make_optional_type(reduce(or_, modified_args))
        else:
            tmp_field.annotation = (
                _make_optional_type(_subscript_type(generic_base, modified_args))
                if generic_base
                else None
            )
        tmp_field.default = None
        tmp_field.default_factory = None
    # If the field is a BaseModel, then recursively convert it's
    # attributes to optionals.
    elif isinstance(annotation, type) and issubclass(annotation, BaseModel):
        tmp_field.annotation = _make_optional_type(
            _make_partial_type(annotation, make_fields_optional=True)
        )
        tmp_field.default = {}
        tmp_field.default_factory = None
    else:
        tmp_field.annotation = _make_optional_type(field.annotation)
        tmp_field.default = None
        tmp_field.default_factory = None

    return tmp_field.annotation, tmp_field


class PartialBase(Generic[T_Model]):
    @classmethod
    @cache
    def get_partial_model(cls) -> type[T_Model]:
        """Return a partial model for holding incomplete streaming data.

        With completeness-based validation, we use model_construct() to build
        partial objects without validation. This method creates a model with
        all fields optional and stores a reference to the original model
        for validation when JSON is complete.
        """
        assert issubclass(cls, BaseModel), (
            f"{cls.__name__} must be a subclass of BaseModel"
        )

        model_name = (
            cls.__name__
            if cls.__name__.startswith("Partial")
            else f"Partial{cls.__name__}"
        )

        # Create partial model with optional fields
        partial_model = create_model(  # ty: ignore[no-matching-overload]
            model_name,
            __base__=cls,
            __module__=cls.__module__,
            **{
                field_name: _make_field_optional(field_info)
                for field_name, field_info in cls.model_fields.items()
            },
        )

        # Store reference to original model for validation of complete objects
        original = getattr(cls, "_original_model", cls)
        partial_model._original_model = original  # type: ignore[attr-defined]

        return partial_model

    @classmethod
    def from_streaming_response(
        cls,
        completion: Iterable[Any],
        stream_extractor: Callable[[Iterable[Any]], Generator[str, None, None]],
        chunk_parser: Callable[..., Generator[T_Model, None, None]] | None = None,
        **kwargs: Any,
    ) -> Generator[T_Model, None, None]:
        if stream_extractor is None:
            raise ValueError("stream_extractor is required for streaming responses")
        try:
            json_chunks = stream_extractor(completion)
            parser = chunk_parser or cls.model_from_chunks
            yield from parser(json_chunks, **kwargs)
        finally:
            close = getattr(completion, "close", None)
            if callable(close):
                close()

    @classmethod
    async def from_streaming_response_async(
        cls,
        completion: AsyncGenerator[Any, None],
        stream_extractor: Callable[
            [AsyncGenerator[Any, None]], AsyncGenerator[str, None]
        ],
        chunk_parser: Callable[..., AsyncGenerator[T_Model, None]] | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[T_Model, None]:
        if stream_extractor is None:
            raise ValueError("stream_extractor is required for streaming responses")
        from inspect import isawaitable

        try:
            json_chunks = stream_extractor(completion)
            parser = chunk_parser or cls.model_from_chunks_async
            async for item in parser(json_chunks, **kwargs):
                yield item
        finally:
            close = getattr(completion, "aclose", None) or getattr(
                completion, "close", None
            )
            if callable(close):
                result = close()
                if isawaitable(result):
                    await result

    @classmethod
    def model_from_chunks(
        cls, json_chunks: Iterable[Any], **kwargs: Any
    ) -> Generator[T_Model, None, None]:
        potential_object = ""
        sanitize = _JsonControlCharSanitizer()
        partial_model = cls.get_partial_model()
        # Always use trailing-strings mode to preserve incomplete data during streaming
        # PartialLiteralMixin is deprecated - completeness-based validation handles Literals
        partial_mode = "trailing-strings"
        final_obj = None
        for chunk in json_chunks:
            if chunk is None:
                continue
            if not isinstance(chunk, str):
                try:
                    chunk = str(chunk)
                except Exception:
                    continue
            potential_object += sanitize(chunk)
            obj = process_potential_object(
                potential_object, partial_mode, partial_model, **kwargs
            )
            final_obj = obj
            yield obj

        # Final validation: only validate if the JSON is structurally complete
        # If JSON is incomplete (stream ended mid-object), skip validation.
        # Validate the accumulated JSON itself rather than a
        # model_dump(exclude_none=True) round-trip, which would strip fields
        # the model legitimately returned as null and make required-but-nullable
        # fields fail re-validation as "missing".
        if final_obj is not None:
            original_model = getattr(cls, "_original_model", None)
            if original_model is not None:
                json_str = potential_object.strip() or "{}"
                if is_json_complete(json_str):
                    original_model.model_validate(
                        from_json(json_str.encode()), **kwargs
                    )

    @classmethod
    async def model_from_chunks_async(
        cls, json_chunks: AsyncGenerator[str, None], **kwargs: Any
    ) -> AsyncGenerator[T_Model, None]:
        potential_object = ""
        sanitize = _JsonControlCharSanitizer()
        partial_model = cls.get_partial_model()
        # Always use trailing-strings mode to preserve incomplete data during streaming
        # PartialLiteralMixin is deprecated - completeness-based validation handles Literals
        partial_mode = "trailing-strings"
        final_obj = None
        async for chunk in json_chunks:
            if chunk is None:
                continue
            if not isinstance(chunk, str):
                try:
                    chunk = str(chunk)
                except Exception:
                    continue
            potential_object += sanitize(chunk)
            obj = process_potential_object(
                potential_object, partial_mode, partial_model, **kwargs
            )
            final_obj = obj
            yield obj

        # Final validation: only validate if the JSON is structurally complete
        # If JSON is incomplete (stream ended mid-object), skip validation.
        # Validate the accumulated JSON itself rather than a
        # model_dump(exclude_none=True) round-trip, which would strip fields
        # the model legitimately returned as null and make required-but-nullable
        # fields fail re-validation as "missing".
        if final_obj is not None:
            original_model = getattr(cls, "_original_model", None)
            if original_model is not None:
                json_str = potential_object.strip() or "{}"
                if is_json_complete(json_str):
                    original_model.model_validate(
                        from_json(json_str.encode()), **kwargs
                    )

    @staticmethod
    def extract_json(
        completion: Iterable[Any],
        stream_extractor: Callable[[Iterable[Any]], Generator[str, None, None]] | Any,
        on_event: Callable[..., Any] | None = None,
    ) -> Generator[str, None, None]:
        from instructor.v2.core.mode import Mode

        if stream_extractor in {
            Mode.RESPONSES_TOOLS,
            Mode.RESPONSES_TOOLS_WITH_INBUILT_TOOLS,
        }:
            from openai.types.responses import (
                ResponseFunctionCallArgumentsDeltaEvent,
                ResponseReasoningSummaryTextDeltaEvent,
                ResponseReasoningSummaryTextDoneEvent,
            )

            for chunk in completion:
                if isinstance(chunk, ResponseFunctionCallArgumentsDeltaEvent):
                    yield chunk.delta
                elif on_event and isinstance(
                    chunk,
                    (
                        ResponseReasoningSummaryTextDeltaEvent,
                        ResponseReasoningSummaryTextDoneEvent,
                    ),
                ):
                    on_event(chunk)
            return
        if stream_extractor is None:
            raise ValueError("stream_extractor is required for streaming responses")
        yield from stream_extractor(completion)

    @staticmethod
    async def extract_json_async(
        completion: AsyncGenerator[Any, None],
        stream_extractor: Callable[
            [AsyncGenerator[Any, None]], AsyncGenerator[str, None]
        ]
        | Any,
        on_event: Callable[..., Any] | None = None,
    ) -> AsyncGenerator[str, None]:
        import inspect

        from instructor.v2.core.mode import Mode

        if stream_extractor in {
            Mode.RESPONSES_TOOLS,
            Mode.RESPONSES_TOOLS_WITH_INBUILT_TOOLS,
        }:
            from openai.types.responses import (
                ResponseFunctionCallArgumentsDeltaEvent,
                ResponseReasoningSummaryTextDeltaEvent,
                ResponseReasoningSummaryTextDoneEvent,
            )

            async for chunk in completion:
                if isinstance(chunk, ResponseFunctionCallArgumentsDeltaEvent):
                    yield chunk.delta
                elif on_event and isinstance(
                    chunk,
                    (
                        ResponseReasoningSummaryTextDeltaEvent,
                        ResponseReasoningSummaryTextDoneEvent,
                    ),
                ):
                    maybe_awaitable = on_event(chunk)
                    if inspect.isawaitable(maybe_awaitable):
                        await maybe_awaitable
            return
        if stream_extractor is None:
            raise ValueError("stream_extractor is required for streaming responses")
        async for chunk in stream_extractor(completion):
            yield chunk


class Partial(Generic[T_Model]):
    """Generate a new class which has PartialBase as a base class.

    Notes:
        This will enable partial validation of the model while streaming.

    Example:
        Partial[SomeModel]
    """

    def __new__(
        cls,
        *args: object,  # noqa
        **kwargs: object,  # noqa
    ) -> Partial[T_Model]:
        """Cannot instantiate.

        Raises:
            TypeError: Direct instantiation not allowed.
        """
        raise TypeError("Cannot instantiate abstract Partial class.")

    def __init_subclass__(
        cls,
        *args: object,
        **kwargs: object,
    ) -> NoReturn:
        """Cannot subclass.

        Raises:
           TypeError: Subclassing not allowed.
        """
        raise TypeError(f"Cannot subclass {cls.__module__}.Partial")

    def __class_getitem__(
        cls,
        wrapped_class: type[T_Model] | tuple[type[T_Model], type[MakeFieldsOptional]],
    ) -> type[T_Model]:
        """Convert model to one that inherits from PartialBase.

        We don't make the fields optional at this point, we just wrap them with `Partial` so the names of the nested models will be
        `Partial{ModelName}`. We want the output of `model_json_schema()` to
        reflect the name change, but everything else should be the same as the
        original model. During validation, we'll generate a true partial model
        to support partially defined fields.

        """
        if _processing_models.get() is None:
            token = _processing_models.set(set())
            try:
                return cls.__class_getitem__(wrapped_class)
            finally:
                _processing_models.reset(token)

        processing_models = _processing_models.get()
        assert processing_models is not None

        make_fields_optional = None
        if isinstance(wrapped_class, tuple):
            wrapped_class, make_fields_optional = wrapped_class

        def _wrap_models(field: FieldInfo) -> tuple[object, FieldInfo]:
            tmp_field = deepcopy(field)

            annotation = field.annotation

            # Handle generics (like List, Dict, etc.)
            if get_origin(annotation) is not None:
                # Get the generic base (like List, Dict) and its arguments (like User in List[User])
                generic_base = get_origin(annotation)
                generic_args = get_args(annotation)

                modified_args = tuple(_process_generic_arg(arg) for arg in generic_args)

                # Reconstruct the generic type with modified arguments
                if generic_base is UNION_TYPE:
                    tmp_field.annotation = reduce(or_, modified_args)
                else:
                    tmp_field.annotation = (
                        generic_base[modified_args] if generic_base else None
                    )
            # If the field is a BaseModel, then recursively convert it's
            # attributes to optionals.
            elif isinstance(annotation, type) and issubclass(annotation, BaseModel):
                # Prevent infinite recursion for self-referential models
                if annotation in processing_models:
                    tmp_field.annotation = (
                        annotation  # Already processing, keep unwrapped
                    )
                else:
                    processing_models.add(annotation)
                    try:
                        tmp_field.annotation = Partial[annotation]
                    finally:
                        processing_models.discard(annotation)
            return tmp_field.annotation, tmp_field

        model_name = (
            wrapped_class.__name__
            if wrapped_class.__name__.startswith("Partial")
            else f"Partial{wrapped_class.__name__}"
        )

        partial_model = create_model(  # ty: ignore[no-matching-overload]
            model_name,
            __base__=(wrapped_class, PartialBase),
            __module__=wrapped_class.__module__,
            **{
                field_name: (
                    _make_field_optional(field_info)
                    if make_fields_optional is not None
                    else _wrap_models(field_info)
                )
                for field_name, field_info in wrapped_class.model_fields.items()
            },
        )

        # Store reference to original model for final validation
        partial_model._original_model = wrapped_class  # type: ignore[attr-defined]

        return partial_model
