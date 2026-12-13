from __future__ import annotations

import json
import typing
import weakref
from collections.abc import Callable, Iterable
from dataclasses import is_dataclass
from functools import wraps
from importlib import import_module
from threading import RLock
from typing import Any, Literal, TypeVar, cast, get_args, get_origin

from pydantic import BaseModel, ConfigDict, TypeAdapter, create_model
from typing_extensions import NotRequired, ReadOnly, Required, Self, Unpack

from instructor._deprecations import warn_deprecated
from instructor.v2.core.errors import require_complete
from instructor.v2.core.messages import message_text
from instructor.v2.core.protocols import Context, Payload, _ParseOptions
from instructor.v2.core.protocols import parse as _parse
from instructor.v2.core.providers import Mode, Provider, _resolve
from instructor.v2.core.utils import UNION_ORIGINS, classproperty, is_model

Model = TypeVar("Model", bound=BaseModel)


def _handle_incomplete_output(completion: Any) -> None:
    choices = getattr(completion, "choices", None)
    reason = choices[0].finish_reason if choices else getattr(completion, "stop_reason", None)
    require_complete(completion, reason)


def _extract_text_content(completion: Any) -> str:
    """Extract text from Chat, Gemini, Messages or Converse completions."""
    if choices := getattr(completion, "choices", None):
        return message_text(choices[0].message.content)
    if hasattr(completion, "text"):
        return completion.text
    for block in getattr(completion, "content", ()):
        if block.type == "text":
            return block.text
    match completion:
        case {"output": {"message": {"content": [{"text": text}, *_]}}}:
            return text
    return ""


def _validate_model_from_json(
    cls: type[Any], json_str: str, validation_context: Context = None, strict: bool | None = None
) -> Any:
    """Keep model overrides and let the retry policy handle validation errors."""
    text = json_str.strip()
    if text.endswith("```") and (end := text.find("\n")) >= 0 and text[:end].rstrip().lower() in {"```", "```json"}:
        from instructor.v2.core.json import extract_json_from_codeblock

        json_str = extract_json_from_codeblock(text[end + 1 : -3].strip())
    if strict:
        validate = getattr(cls, "model_validate_json", None) or TypeAdapter(cls).validate_json
        return validate(json_str, context=validation_context, strict=True)
    # Permissive parsing allows literal control characters inside strings.
    validate = cls.model_validate if hasattr(cls, "model_validate_json") else TypeAdapter(cls).validate_python
    return validate(json.loads(json_str, strict=False), context=validation_context, strict=False)


def _legacy_parser(name: str, provider: Provider, mode: Mode, default: bool | None = None):
    """Keep the deprecated class methods bound to the calling subclass."""
    action = f"ResponseSchema.from_response(..., provider=Provider.{provider.name}, mode=Mode.{mode.name})."
    warning = f"ResponseSchema.{name} is deprecated. Use {action}"

    def parse(
        cls: type[ResponseSchema], completion: Any, validation_context: Context = None, strict: bool | None = default
    ) -> BaseModel:
        return cls._parse_with_registry(
            completion,
            mode=mode,
            provider=provider,
            validation_context=validation_context,
            strict=strict,
            warning=warning,
        )

    parse.__name__ = name
    parse.__qualname__ = f"ResponseSchema.{name}"
    parse.__doc__ = warning
    return classmethod(parse)


def _declaration(provider: str) -> Callable[[type[BaseModel]], Any]:
    module = f"instructor.v2.providers.{provider}.schema"
    name = f"generate_{provider}_schema"
    return lambda cls: getattr(import_module(module), name)(cls)


class ResponseSchema(BaseModel):
    # Provider declarations resolve lazily on the concrete Pydantic subclass.
    model_config = ConfigDict(ignored_types=(classproperty,))
    openai_schema = classproperty[Payload](_declaration("openai"))
    anthropic_schema = classproperty[Payload](_declaration("anthropic"))
    gemini_schema = classproperty[Any](_declaration("gemini"))

    @classmethod
    def from_response(
        cls: type[Self],
        completion: object,
        validation_context: Context = None,
        strict: bool | None = None,
        mode: Mode = Mode.TOOLS,
        provider: Provider = Provider.OPENAI,
    ) -> Self:
        """Parse a completion through the registered provider and mode."""
        from instructor.v2.core.registry import mode_registry
        from instructor.v2.core.utils import reject_async_validators

        reject_async_validators(cls)
        handlers = mode_registry.get_handlers(*_resolve(mode, provider))
        return _parse(handlers.response_parser, completion, cls, validation_context, strict)

    @classmethod
    def _parse_with_registry(
        cls, completion: Any, *, warning: str | None = None, **options: Unpack[_ParseOptions]
    ) -> Self:
        if warning:
            warn_deprecated(warning)
        return cls.from_response(completion, **options)

    parse_genai_structured_outputs = _legacy_parser("parse_genai_structured_outputs", Provider.GENAI, Mode.JSON)
    parse_genai_tools = _legacy_parser("parse_genai_tools", Provider.GENAI, Mode.TOOLS)
    parse_cohere_json_schema = _legacy_parser("parse_cohere_json_schema", Provider.COHERE, Mode.JSON_SCHEMA)
    parse_anthropic_tools = _legacy_parser("parse_anthropic_tools", Provider.ANTHROPIC, Mode.TOOLS)
    parse_anthropic_json = _legacy_parser("parse_anthropic_json", Provider.ANTHROPIC, Mode.JSON)
    parse_bedrock_json = _legacy_parser("parse_bedrock_json", Provider.BEDROCK, Mode.MD_JSON)
    parse_bedrock_tools = _legacy_parser("parse_bedrock_tools", Provider.BEDROCK, Mode.TOOLS)
    parse_gemini_json = _legacy_parser("parse_gemini_json", Provider.GEMINI, Mode.JSON)
    parse_gemini_tools = _legacy_parser("parse_gemini_tools", Provider.GEMINI, Mode.TOOLS)
    parse_vertexai_json = _legacy_parser("parse_vertexai_json", Provider.VERTEXAI, Mode.JSON)
    parse_cohere_tools = _legacy_parser("parse_cohere_tools", Provider.COHERE, Mode.TOOLS)
    parse_writer_tools = _legacy_parser("parse_writer_tools", Provider.WRITER, Mode.TOOLS)
    parse_writer_json = _legacy_parser("parse_writer_json", Provider.WRITER, Mode.MD_JSON)
    parse_functions = _legacy_parser("parse_functions", Provider.OPENAI, Mode.TOOLS)
    parse_responses_tools = _legacy_parser("parse_responses_tools", Provider.OPENAI, Mode.RESPONSES_TOOLS)
    parse_tools = _legacy_parser("parse_tools", Provider.OPENAI, Mode.TOOLS)
    parse_mistral_structured_outputs = _legacy_parser(
        "parse_mistral_structured_outputs", Provider.MISTRAL, Mode.JSON_SCHEMA
    )
    parse_json = _legacy_parser("parse_json", Provider.OPENAI, Mode.JSON)
    parse_vertexai_tools = _legacy_parser("parse_vertexai_tools", Provider.VERTEXAI, Mode.TOOLS, False)


_SCALAR_IDS = frozenset(map(id, (str, int, bool, float, bytes, type(None), ...)))
_ALIAS_CONTAINERS = (dict, list, set, frozenset, tuple, Required, NotRequired, ReadOnly, *UNION_ORIGINS)


def _alias_key(hint: Any, revisions: list[object]) -> object:
    """Keep argument order. Unions compare equal even when their wire schemas differ."""
    if id(hint) in _SCALAR_IDS:
        return hint
    if isinstance(hint, type) and (BaseModel in hint.__mro__ or is_dataclass(hint)):
        # Pin the validator on the live result so neither identity can be recycled.
        revisions.append(getattr(hint, "__pydantic_validator__", None))
        return id(hint), id(revisions[-1])
    origin, args = get_origin(hint), get_args(hint)
    match origin:
        case typing.Literal if all(type(v) in (str, bytes, int, bool, type(None)) for v in args):
            return Literal, tuple((type(v), v) for v in args)
        case record if is_dataclass(record):
            args = (record, *args)  # Pin the generic record's validator as well.
        case _ if origin not in _ALIAS_CONTAINERS:
            return None  # Forward references and Annotated metadata may change.
    return _composite_key((type(hint), id(origin)), args, revisions)


def _composite_key(shape: object, fields: Iterable[Any], revisions: list[object]) -> object:
    """A record or container is cacheable only when every field has a stable key."""
    children = tuple(_alias_key(child, revisions) for child in fields)
    return (shape, children) if None not in children else None


class _ModelCache(weakref.WeakValueDictionary[object, type[BaseModel]]):
    """Only live models retain their source and revision. Keys never own user classes."""

    def __init__(self, build: Callable[[Any], type[BaseModel]]) -> None:
        super().__init__()
        self.build = build
        self._lock = RLock()

    def resolve(self, source: Any) -> type[BaseModel]:
        if issubclass(type(source), type):
            revision = getattr(source, "__pydantic_validator__", None)
            return self.cached((id(source), id(revision)), source, revision)
        revisions: list[object] = []
        return self.cached(_alias_key(source, revisions), source, revisions)

    def cached(self, key: object, source: Any, revision: object) -> type[BaseModel]:
        if key is None:
            return self.build(source)
        with self._lock:
            model = self.get(key)
            if model is None:
                model = self.build(source)
                cast(Any, model).__instructor_source_validator__ = (source, revision)
                self[key] = model
            return model


def _wrap_schema(cls: type[BaseModel]) -> type[BaseModel]:
    schema = create_model(cls.__name__, __base__=(cls, ResponseSchema))
    wraps(cls, updated=())(cast(Any, schema))
    return schema


_response_schema_cache = _ModelCache(_wrap_schema)


def response_schema(cls: type[Model]) -> type[Model]:
    """Wrap a Pydantic model class to add ResponseSchema behavior."""
    if not is_model(cls):
        got = cls.__name__ if isinstance(cls, type) else type(cls).__name__
        raise TypeError(f"response_model must be a subclass of pydantic.BaseModel, got {got}")

    return cast(type[Model], _response_schema_cache.resolve(cls))


# Backward compatibility aliases
openai_schema = response_schema
OpenAISchema = ResponseSchema
