"""Google-specific utilities (Gemini, GenAI, VertexAI)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from copy import deepcopy
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from instructor._optional import sdk_attribute
from instructor._types import Message
from instructor.v2.core.errors import ConfigurationError
from instructor.v2.core.handler import Model, Payload, Request
from instructor.v2.core.messages import get_message_content, with_instruction
from instructor.v2.core.multimodal import PDF, Audio, Image
from instructor.v2.core.streaming import supports_stream
from instructor.v2.core.wire_schema import _local_ref, schema_children, schema_instruction, wire_schema
from instructor.v2.dsl.partial import _partials
from instructor.v2.providers.genai.request import _LEGACY_OPTIONS as _OPENAI_TO_GEMINI_MAP
from instructor.v2.providers.genai.request import OPENAI_TO_GEMINI_MAP, apply_openai_generation_config
from instructor.v2.providers.genai.request import update_genai_kwargs as update_genai_kwargs

if TYPE_CHECKING:
    from google.genai import types as genai_types
    from google.genai.types import Content as GenAIContent
    from google.genai.types import File as GenAIFile
else:
    GenAIContent = GenAIFile = Any


@lru_cache(maxsize=1)
def _default_safety_thresholds() -> dict[Any, Any] | None:
    # A legacy client should not need a second SDK just for its enum members.
    for name in ("google.generativeai.types", "google.genai.types"):
        sdk = sdk_attribute(name)
        if hasattr(sdk, "HarmBlockThreshold") and hasattr(sdk, "HarmCategory"):
            harm = sdk.HarmCategory
            blocked = (
                harm.HARM_CATEGORY_HATE_SPEECH,
                harm.HARM_CATEGORY_HARASSMENT,
                harm.HARM_CATEGORY_DANGEROUS_CONTENT,
            )
            return dict.fromkeys(blocked, sdk.HarmBlockThreshold.BLOCK_ONLY_HIGH)
    return None


def _get_model_schema(response_model: Any) -> Payload:
    schema = getattr(response_model, "model_json_schema", {})
    return wire_schema(response_model) if callable(schema) else schema


def _get_model_name(response_model: Any) -> str:
    return getattr(response_model, "__name__", "Model")


def is_truncated_at_max_tokens(response: Any) -> bool:
    candidates = getattr(response, "candidates", None)
    reason = getattr(candidates[0], "finish_reason", None) if candidates else None
    return getattr(reason, "name", None) == "MAX_TOKENS" or str(reason).rpartition(".")[2] == "MAX_TOKENS"


def _candidate_text(chunk: Any) -> str | None:
    return chunk.candidates[0].content.parts[0].text


def extract_gemini_chunk_text(chunk: Any) -> str | None:
    try:
        return chunk.text
    except (AttributeError, ValueError) as exc:
        # Let the stream decoder skip empty candidates and usage-only events.
        if part_text := _candidate_text(chunk):
            return part_text
        if "valid `Part`" in str(exc):
            return None  # The legacy SDK rejects a finish event with no text.
        raise


def _system_text(messages: Iterable[object]) -> Iterator[str]:
    for turn in messages:
        if not isinstance(turn, dict) or turn.get("role") != "system":
            continue
        content = turn.get("content")
        for part in content if isinstance(content, list) else (content,):
            if isinstance(part, dict) and part.get("type") == "text":
                part = part.get("text")
            if isinstance(part, str):
                yield part


def transform_to_gemini_prompt(messages_chatgpt: Sequence[Message]) -> list[Payload]:
    """Hoist system text without changing the caller's messages."""
    turns: list[Payload] = [
        {"role": "user" if message["role"] == "user" else "model", "parts": get_message_content(message)}
        for message in messages_chatgpt
        if message.get("role") in ("user", "assistant")
    ]
    if prompt := "\n\n".join(filter(None, _system_text(messages_chatgpt))):
        if not turns:
            turns.append({"role": "user", "parts": []})
        turns[0]["parts"].insert(0, f"*{prompt}*")
    return turns


def verify_no_unions(obj: Payload) -> bool:  # noqa: ARG001
    return True


class _FunctionSchema(BaseModel, defer_build=True):
    description: str | None = None
    enum: list[str] | None = None
    example: Any | None = None
    format: str | None = None
    nullable: bool | None = None
    items: _FunctionSchema | None = None
    required: list[str] | None = None
    type: str | None = None
    anyOf: list[Payload] | None = None
    properties: dict[str, _FunctionSchema] | None = None


def _resolve_refs(obj: Payload, extra: str, project: Callable[[Payload], None] | None = None) -> Payload:
    """Expand references only in schema positions. Examples and defaults are opaque."""
    try:
        import jsonref
    except ImportError as err:
        raise ConfigurationError(
            f"The 'jsonref' package is required for structured output. Install 'instructor[{extra}]'."
        ) from err

    # Resolve against the original definitions, copying only referenced nodes.
    schema = deepcopy({key: value for key, value in obj.items() if key != "$defs"})
    remaining = 4096

    def visit(node: Payload, active: frozenset[str]) -> None:
        nonlocal remaining
        while isinstance(ref := node.get("$ref"), str):
            if ref in active:
                raise ConfigurationError("Recursive references cannot be expanded into Google tool parameters")
            if not remaining:
                raise ConfigurationError("Google tool schema reference expansion limit exceeded")
            remaining -= 1
            active = active | {ref}
            try:
                target = _local_ref(obj, ref)
                if not isinstance(target, dict):
                    raise ValueError("Expected a schema object")
            except (LookupError, TypeError, ValueError) as exc:
                raise jsonref.JsonRefError(f"Unresolvable JSON pointer {ref!r}: {exc}", node) from exc
            del node["$ref"]
            node.update(deepcopy(target) | node)
        node.pop("$defs", None)
        for _, child in schema_children(node):
            visit(child, active)
        if project:
            project(node)

    visit(schema, frozenset())
    return schema


def map_to_gemini_function_schema(obj: Payload) -> Payload:
    def project(node: Payload) -> None:
        variants = node.get("anyOf", ())
        if len(variants) == 2:
            non_null = [item for item in variants if item.get("type") != "null"]
            if len(non_null) == 1:
                del node["anyOf"]
                node.update(non_null[0] | node, nullable=True)
        if "enum" in node:
            node.setdefault("format", "enum")

    schema = _resolve_refs(obj, "google-genai", project)
    if not verify_no_unions(schema):
        raise ValueError("Gemini does not support Union types (except Optional). Please change your function schema")

    return _FunctionSchema.model_validate(schema).model_dump(exclude_none=True)


def _google_parameters(model: Model) -> Payload:
    return map_to_gemini_function_schema(model.model_json_schema())


def map_to_genai_schema(obj: Payload | Model) -> genai_types.Schema:
    from google.genai import types

    schema = wire_schema(obj, _google_parameters) if isinstance(obj, type) else map_to_gemini_function_schema(obj)
    return types.Schema.model_validate(schema)


def update_gemini_kwargs(kwargs: Payload) -> Payload:
    result = kwargs.copy()
    if "generation_config" in result:
        config = dict(result["generation_config"] or {})
        result["generation_config"] = apply_openai_generation_config(config, config, _OPENAI_TO_GEMINI_MAP)
    if "messages" in result:
        result["contents"] = transform_to_gemini_prompt(result.pop("messages"))

    if isinstance(result.get("safety_settings"), (list, tuple)):
        return result  # The SDK also accepts native, explicitly configured entries.
    settings = dict(result.get("safety_settings") or {})
    for category, threshold in (_default_safety_thresholds() or {}).items():
        current = settings.get(category)
        # Legacy protobufs use numeric ranks. GenAI enums are strings, whose
        # lexical order does not reflect the strength of the safety threshold.
        if isinstance(current, int):
            weaker = current > (threshold if isinstance(threshold, int) else 3)
        else:
            weaker = current in (None, "BLOCK_NONE", "OFF", "HARM_BLOCK_THRESHOLD_UNSPECIFIED")
        if weaker:
            settings[category] = threshold
    result["safety_settings"] = settings
    return result


def extract_genai_system_message(messages: Sequence[object]) -> str:
    system = "".join(part + "\n\n" for part in _system_text(messages))
    if system and all(isinstance(turn, dict) and turn.get("role") == "system" for turn in messages):
        raise ValueError("At least one user message must be included. A system message alone is not sufficient.")
    if any(close in system.partition(start)[2] for start, close in (("{{", "}}"), ("{%", "%}"))):
        raise ValueError("Jinja templating is not supported in system messages with Google GenAI, only user messages.")
    return system


def _part(item: Any) -> genai_types.Part:
    if isinstance(item, str):
        from google.genai import types

        return types.Part.from_text(text=item)
    if isinstance(item, (Image, Audio, PDF)):
        return item.to_genai()
    raise ValueError(f"Unsupported content item type: {type(item)}")


def convert_to_genai_messages(
    messages: Sequence[str | Payload | GenAIContent | GenAIFile],
) -> list[GenAIContent | GenAIFile]:
    from google.genai import types

    result: list[GenAIContent | GenAIFile] = []
    for message in messages:
        if isinstance(message, (types.Content, types.File)):
            result.append(message)
            continue
        if isinstance(message, str):
            role, content = "user", message
        elif isinstance(message, dict):
            if "role" not in message or "content" not in message:
                raise AssertionError("GenAI messages need both role and content")
            role, content = message["role"], message["content"]
            if role == "system":
                continue
            if role not in ("user", "model"):
                raise ValueError(f"Unsupported role: {role}")
        else:
            raise ValueError(f"Unsupported message type: {type(message)}")
        if not isinstance(content, (list, str)):
            raise ValueError(f"Unsupported content type: {type(content)}")
        parts = [_part(content)] if isinstance(content, str) else list(map(_part, content))
        result.append(types.Content(role=role, parts=parts))
    return result


def _system(kwargs: Payload) -> str | None:
    prompt = kwargs.pop("system", None)
    return extract_genai_system_message(kwargs["messages"]) if prompt is None and "messages" in kwargs else prompt


_RESERVED = {"generation_config", "safety_settings", "thinking_config", "cached_content", "response_model", "kwargs"}
_GENERATION_KEYS = _RESERVED.union(OPENAI_TO_GEMINI_MAP)


def _configure_genai(
    options: Payload,
    schema: Payload | None,
    autodetect_images: bool,
    media: Callable[[list[Any], bool], list[Any]] | None = None,
    *,
    tool: Model | None = None,
) -> Payload:
    from google.genai import types

    from instructor.v2.core.multimodal import extract_genai_multimodal_content

    system = _system(options)
    if "messages" in options or "contents" not in options:
        turns = convert_to_genai_messages(options.pop("messages", []))
        options["contents"] = (media or extract_genai_multimodal_content)(turns, autodetect_images)
    config = update_genai_kwargs(options, schema)
    if config.get("cached_content") is None:
        if system:
            config["system_instruction"] = system
        if tool is not None:
            config.update(_genai_tool(tool))
    if config:
        options["config"] = types.GenerateContentConfig(**config)
    for key in options.keys() & _GENERATION_KEYS:
        del options[key]
    return options


def handle_genai_message_conversion(new_kwargs: Payload, autodetect_images: bool = False) -> Payload:
    return _configure_genai(new_kwargs, {}, autodetect_images)


def _gemini(model: Any, kwargs: Payload, *, tools: bool) -> Request:
    if "model" in kwargs:
        raise ConfigurationError(
            "Gemini `model` must be set while patching the client, not passed as a parameter to the create method"
        )
    if model is not None:
        kwargs = kwargs.copy()
        if tools:
            kwargs["tools"] = [model.gemini_schema]
            policy = {"mode": "ANY", "allowed_function_names": [_get_model_name(model)]}
            kwargs["tool_config"] = {"function_calling_config": policy}
        else:
            source = model if callable(getattr(model, "model_json_schema", None)) else _get_model_schema(model)
            kwargs["messages"] = with_instruction(kwargs.get("messages") or [], schema_instruction(source))
            config = kwargs.get("generation_config") or {}
            kwargs["generation_config"] = dict(config, response_mime_type="application/json")
    return model, update_gemini_kwargs(kwargs)


def handle_gemini_json(response_model: type[Any] | None, new_kwargs: Payload) -> Request:
    return _gemini(response_model, new_kwargs, tools=False)


def handle_gemini_tools(response_model: type[Any] | None, new_kwargs: Payload) -> Request:
    return _gemini(response_model, new_kwargs, tools=True)


def _genai_tool(model: type[Any]) -> Payload:
    from google.genai import types

    name = _get_model_name(model)
    params = map_to_genai_schema(model if issubclass(model, BaseModel) else _get_model_schema(model))
    call = types.FunctionDeclaration(name=name, description=model.__doc__, parameters=params)
    policy = types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.ANY, allowed_function_names=[name])
    tool = types.Tool(function_declarations=[call])
    return {"tools": [tool], "tool_config": types.ToolConfig(function_calling_config=policy)}


def _wrap_streaming_model(response_model: Model | None, stream: bool) -> Model | None:
    if stream and isinstance(response_model, type) and not supports_stream(response_model):
        return _partials.resolve(response_model)
    return response_model


def _handle_genai(
    response_model: Model | None, new_kwargs: Payload, autodetect_images: bool, *, tools: bool
) -> Request:
    model = _wrap_streaming_model(response_model, bool(new_kwargs.get("stream")))
    if model is None:
        return None, handle_genai_message_conversion(new_kwargs, autodetect_images=autodetect_images)
    schema = {} if tools else {"response_mime_type": "application/json", "response_schema": model}
    return model, _configure_genai(new_kwargs, schema, autodetect_images, tool=model if tools else None)


def handle_genai_structured_outputs(
    response_model: Model | None, new_kwargs: Payload, autodetect_images: bool = False
) -> Request:
    return _handle_genai(response_model, new_kwargs, autodetect_images, tools=False)


def handle_genai_tools(response_model: Model | None, new_kwargs: Payload, autodetect_images: bool = False) -> Request:
    return _handle_genai(response_model, new_kwargs, autodetect_images, tools=True)


def handle_vertexai_parallel_tools(response_model: type[Any], new_kwargs: Payload) -> tuple[Any, Payload]:
    from instructor.v2.providers.vertexai.parallel import VertexAIParallelModel

    if response_model is None:
        return None, new_kwargs
    if new_kwargs.get("stream"):
        raise ConfigurationError("stream=True is not supported when using VERTEXAI_PARALLEL_TOOLS mode")

    handle_vertexai_tools(response_model, new_kwargs)
    return VertexAIParallelModel(typehint=response_model), new_kwargs


def handle_vertexai_tools(response_model: Any, new_kwargs: Payload) -> Request:
    from instructor.v2.providers.vertexai.handlers import vertexai_process_response

    if response_model is not None:
        turns, tools, config = vertexai_process_response(new_kwargs, response_model)
        new_kwargs.update(contents=turns, tools=tools, tool_config=config)
    return response_model, new_kwargs


def handle_vertexai_json(response_model: type[Any] | None, new_kwargs: Payload) -> Request:
    from instructor.v2.providers.vertexai.handlers import vertexai_process_json_response

    if response_model is not None:
        turns, config = vertexai_process_json_response(new_kwargs, response_model)
        new_kwargs.update(contents=turns, generation_config=config)
    return response_model, new_kwargs


def reask_genai_tools(*args: Any, **kwargs: Any) -> Payload:
    """Compatibility shim for the GenAI-owned reask helper."""
    from instructor.v2.providers.genai.handlers import reask_genai_tools as impl

    return impl(*args, **kwargs)
