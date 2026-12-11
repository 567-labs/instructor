from __future__ import annotations

import json
import logging
import warnings
import weakref
from collections.abc import Callable
from dataclasses import is_dataclass
from functools import wraps
from importlib import import_module
from threading import RLock
from typing import Any, Literal, TypeVar, cast, get_args, get_origin

from pydantic import BaseModel, ConfigDict, TypeAdapter, create_model
from typing_extensions import NotRequired, ReadOnly, Required, Self

from instructor.v2.core.errors import IncompleteOutputException
from instructor.v2.core.messages import text_from_content_blocks
from instructor.v2.core.protocols import Context, Payload
from instructor.v2.core.protocols import parse as _parse
from instructor.v2.core.providers import Mode, Provider, _resolve
from instructor.v2.core.utils import UNION_ORIGINS, classproperty, is_model

T = TypeVar("T")
Model = TypeVar("Model", bound=BaseModel)

logger = logging.getLogger("instructor")


def _handle_incomplete_output(completion: Any) -> None:
    choices = getattr(completion, "choices", None)
    if choices and choices[0].finish_reason == "length" or getattr(completion, "stop_reason", None) == "max_tokens":
        raise IncompleteOutputException(last_completion=completion)


def _extract_text_content(completion: Any) -> str:
    """Extract text from Chat, Gemini, Messages or Converse completions."""
    if choices := getattr(completion, "choices", None):
        content = choices[0].message.content
        return (text_from_content_blocks(content) if isinstance(content, list) else content) or ""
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
    """Validate model from JSON string with appropriate error handling."""
    stripped = json_str.strip()
    if stripped.startswith("```"):
        opening, newline, body = stripped.partition("\n")
        if newline and opening.strip().lower() in {"```", "```json"} and body.endswith("```"):
            from instructor.v2.core.json import extract_json_from_codeblock

            json_str = extract_json_from_codeblock(body[:-3].strip())
    try:
        if hasattr(cls, "model_validate_json"):
            validate = cls.model_validate_json if strict else cls.model_validate
        else:
            adapter = TypeAdapter(cls)
            validate = adapter.validate_json if strict else adapter.validate_python
        # Permissive parsing allows literal control characters inside strings.
        value = json_str if strict else json.loads(json_str, strict=False)
        return validate(value, context=validation_context, strict=bool(strict))
    except Exception as exc:
        kind = "JSON decode" if isinstance(exc, json.JSONDecodeError) else "Model validation"
        logger.debug("%s error (%s)", kind, type(exc).__name__)
        raise


def _legacy_parser(name: str, provider: Provider, mode: Mode, default: bool | None = None):
    """Keep the deprecated class methods bound to the calling subclass."""
    recommended = "TOOLS" if mode is Mode.FUNCTIONS else mode.name.removeprefix("ANTHROPIC_")
    target = "" if provider is Provider.OPENAI else f"provider=Provider.{provider.name}, "
    alternative = {
        Provider.OPENAI: " or ResponseSchema.from_response",
        Provider.ANTHROPIC: " or ResponseSchema.from_response with core modes",
    }.get(provider, "")
    action = f"process_response(..., {target}mode=Mode.{recommended}){alternative}."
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
        cls: type[Self],
        completion: Any,
        *,
        mode: Mode,
        provider: Provider,
        validation_context: Context = None,
        strict: bool | None = None,
        warning: str | None = None,
    ) -> Self:
        if warning:
            warnings.warn(warning, DeprecationWarning, stacklevel=2)
        return cls.from_response(
            completion, validation_context=validation_context, strict=strict, mode=mode, provider=provider
        )

    parse_genai_structured_outputs = _legacy_parser("parse_genai_structured_outputs", Provider.GENAI, Mode.JSON)
    parse_genai_tools = _legacy_parser("parse_genai_tools", Provider.GENAI, Mode.TOOLS)
    parse_cohere_json_schema = _legacy_parser("parse_cohere_json_schema", Provider.COHERE, Mode.JSON_SCHEMA)
    parse_anthropic_tools = _legacy_parser("parse_anthropic_tools", Provider.ANTHROPIC, Mode.ANTHROPIC_TOOLS)
    parse_anthropic_json = _legacy_parser("parse_anthropic_json", Provider.ANTHROPIC, Mode.ANTHROPIC_JSON)
    parse_bedrock_json = _legacy_parser("parse_bedrock_json", Provider.BEDROCK, Mode.MD_JSON)
    parse_bedrock_tools = _legacy_parser("parse_bedrock_tools", Provider.BEDROCK, Mode.TOOLS)
    parse_gemini_json = _legacy_parser("parse_gemini_json", Provider.GEMINI, Mode.MD_JSON)
    parse_gemini_tools = _legacy_parser("parse_gemini_tools", Provider.GEMINI, Mode.TOOLS)
    parse_vertexai_json = _legacy_parser("parse_vertexai_json", Provider.VERTEXAI, Mode.MD_JSON)
    parse_cohere_tools = _legacy_parser("parse_cohere_tools", Provider.COHERE, Mode.TOOLS)
    parse_writer_tools = _legacy_parser("parse_writer_tools", Provider.WRITER, Mode.TOOLS)
    parse_writer_json = _legacy_parser("parse_writer_json", Provider.WRITER, Mode.MD_JSON)
    parse_functions = _legacy_parser("parse_functions", Provider.OPENAI, Mode.FUNCTIONS)
    parse_responses_tools = _legacy_parser("parse_responses_tools", Provider.OPENAI, Mode.RESPONSES_TOOLS)
    parse_tools = _legacy_parser("parse_tools", Provider.OPENAI, Mode.TOOLS)
    parse_mistral_structured_outputs = _legacy_parser(
        "parse_mistral_structured_outputs", Provider.MISTRAL, Mode.JSON_SCHEMA
    )
    parse_json = _legacy_parser("parse_json", Provider.OPENAI, Mode.JSON)
    parse_vertexai_tools = _legacy_parser("parse_vertexai_tools", Provider.VERTEXAI, Mode.TOOLS, False)


_ALIAS_CONTAINERS = (dict, list, set, frozenset, tuple, Required, NotRequired, ReadOnly, *UNION_ORIGINS)


def _alias_key(hint: Any, revisions: list[object]) -> object:
    """Keep argument order. Unions compare equal even when their wire schemas differ."""
    if hint is ... or (type(hint) is type and hint in (str, int, bool, float, bytes, type(None))):
        return hint
    if isinstance(hint, type) and (BaseModel in hint.__mro__ or is_dataclass(hint)):
        # Pin the validator on the live result so neither identity can be recycled.
        revisions.append(getattr(hint, "__pydantic_validator__", None))
        return id(hint), id(revisions[-1])
    origin, args = get_origin(hint), get_args(hint)
    if origin is Literal and all(type(v) in (str, bytes, int, bool, type(None)) for v in args):
        return Literal, tuple((type(v), v) for v in args)
    if origin not in _ALIAS_CONTAINERS:
        if not is_dataclass(origin):
            return None  # Forward references and Annotated metadata may change.
        args = (origin, *args)  # Pin the generic record's validator as well as its arguments.
    children = tuple(_alias_key(child, revisions) for child in args)
    return (type(hint), id(origin), children) if None not in children else None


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
