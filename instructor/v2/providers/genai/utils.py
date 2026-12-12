"""Schema and request translation shared by both Google backends."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from instructor._types import Message
from instructor.v2.core import multimodal
from instructor.v2.core.errors import ConfigurationError
from instructor.v2.core.handler import Model, Payload, Request
from instructor.v2.core.messages import get_message_content, tool_correction
from instructor.v2.core.streaming import supports_stream
from instructor.v2.core.wire_schema import _local_ref, schema_children, wire_schema
from instructor.v2.dsl.parallel import google_calls
from instructor.v2.dsl.partial import _partials
from instructor.v2.providers.genai.request import OPENAI_TO_GEMINI_MAP
from instructor.v2.providers.genai.request import update_genai_kwargs as update_genai_kwargs

if TYPE_CHECKING:
    from google.genai import types as genai_types
    from google.genai.types import Content as GenAIContent
    from google.genai.types import File as GenAIFile
else:
    GenAIContent = GenAIFile = Any


def first_candidate(response: Any) -> Any:
    candidates = getattr(response, "candidates", None)
    return candidates[0] if candidates else None


def extract_gemini_chunk_text(chunk: Any) -> str | None:
    try:
        return chunk.text
    except (AttributeError, ValueError):
        candidate = first_candidate(chunk)
        parts = getattr(getattr(candidate, "content", None), "parts", None) or ()
        if not parts and getattr(candidate, "finish_reason", None) in ("STOP", "MAX_TOKENS"):
            return None  # The stream decoder handles token limits separately.
        text = "".join(getattr(p, "text", None) or "" for p in parts if not getattr(p, "thought", False))
        if text:
            return text
        raise


def finish_reason(response: Any) -> str:
    reason = getattr(first_candidate(response), "finish_reason", None)
    return getattr(reason, "name", None) or str(reason).rpartition(".")[2]


def is_truncated_at_max_tokens(response: Any) -> bool:
    return finish_reason(response) == "MAX_TOKENS"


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


# Project only schema keywords. User property names and literal examples are opaque.
_PARAMETERS = frozenset(
    "type properties required items anyOf nullable description enum format example "
    "minimum maximum minItems maxItems minLength maxLength minProperties maxProperties pattern propertyOrdering".split()
)


def _resolve_refs(obj: Payload, project: Callable[[Payload], None]) -> Payload:
    """Expand references only in schema positions. Examples and defaults are opaque."""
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
                raise ConfigurationError(f"Unresolvable JSON pointer {ref!r}: {exc}") from exc
            del node["$ref"]
            node.update(deepcopy(target) | node)
        node.pop("$defs", None)
        for _, child in schema_children(node):
            visit(child, active)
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
        if "const" in node and node.get("type") in ("integer", "string"):
            node.setdefault("enum", [node["const"]])
        if "enum" in node:
            node.setdefault("format", "enum")
            if node.get("type") == "integer":
                node["enum"] = [str(value) for value in node["enum"]]
        for key in list(node):
            if key not in _PARAMETERS or node[key] is None:
                del node[key]

    return _resolve_refs(obj, project)


def _google_parameters(model: Model) -> Payload:
    return map_to_gemini_function_schema(model.model_json_schema())


def map_to_genai_schema(obj: Payload | Model) -> genai_types.Schema:
    from google.genai import types

    schema = wire_schema(obj, _google_parameters) if isinstance(obj, type) else map_to_gemini_function_schema(obj)
    return types.Schema.model_validate(schema)


def extract_genai_system_message(messages: Sequence[object]) -> str:
    system = "".join(part + "\n\n" for part in _system_text(messages))
    if system and all(isinstance(turn, dict) and turn.get("role") == "system" for turn in messages):
        raise ValueError("At least one user message must be included. A system message alone is not sufficient.")
    if any(close in system.partition(start)[2] for start, close in (("{{", "}}"), ("{%", "%}"))):
        raise ValueError("Jinja templating is not supported in system messages with Google GenAI, only user messages.")
    return system


def _part(item: Any) -> genai_types.Part:
    from google.genai import types

    if isinstance(item, types.Part):
        return item
    if isinstance(item, dict) and item.get("type") == "text":
        item = item.get("text")
    if isinstance(item, str):
        return types.Part.from_text(text=item)
    if isinstance(item, (multimodal.Image, multimodal.Audio, multimodal.PDF)):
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
            if role == "assistant":
                role = "model"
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
    history = extract_genai_system_message(kwargs["messages"]) if "messages" in kwargs else None
    return prompt + "\n\n" + history if prompt and history else prompt or history


_RESERVED = {"generation_config", "safety_settings", "thinking_config", "cached_content", "response_model", "kwargs"}
_GENERATION_KEYS = _RESERVED.union(OPENAI_TO_GEMINI_MAP)


def _configure_genai(
    options: Payload, schema: Payload | None, autodetect_images: bool, *, tools: tuple[Model, ...] = ()
) -> Payload:
    from google.genai import types

    system = _system(options)
    if "messages" in options or "contents" not in options:
        turns = convert_to_genai_messages(options.pop("messages", []))
        options["contents"] = multimodal.extract_genai_multimodal_content(turns, autodetect_images)
    config = update_genai_kwargs(options, schema)
    if config.get("cached_content") is None:
        if system:
            config["system_instruction"] = system
        if tools:
            declarations = [generate_gemini_schema(model) for model in tools]
            config["tools"] = [types.Tool(function_declarations=declarations)]
            if "tool_config" not in config:
                policy = types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.ANY, allowed_function_names=[m.__name__ for m in tools]
                )
                config["tool_config"] = types.ToolConfig(function_calling_config=policy)
    if config:
        options["config"] = types.GenerateContentConfig(**config)
    for key in options.keys() & _GENERATION_KEYS:
        del options[key]
    return options


def handle_genai_message_conversion(new_kwargs: Payload, autodetect_images: bool = False) -> Payload:
    return _configure_genai(new_kwargs, {}, autodetect_images)


def generate_gemini_schema(model: Model) -> genai_types.FunctionDeclaration:
    """Declare one function for either Google backend using the Gen AI SDK."""
    from google.genai import types

    return types.FunctionDeclaration(
        name=model.__name__, description=model.__doc__, parameters=map_to_genai_schema(model)
    )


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
    # Passing the class lets the SDK run validators before they receive Instructor's context.
    schema = {} if tools else {"response_mime_type": "application/json", "response_schema": wire_schema(model)}
    return model, _configure_genai(new_kwargs, schema, autodetect_images, tools=(model,) if tools else ())


def handle_genai_structured_outputs(
    response_model: Model | None, new_kwargs: Payload, autodetect_images: bool = False
) -> Request:
    return _handle_genai(response_model, new_kwargs, autodetect_images, tools=False)


def handle_genai_tools(response_model: Model | None, new_kwargs: Payload, autodetect_images: bool = False) -> Request:
    return _handle_genai(response_model, new_kwargs, autodetect_images, tools=True)


def candidate_content(response: Any) -> Any:
    return getattr(first_candidate(response), "content", None)


def _correction(kwargs: Payload, content: Any, *parts: Any) -> Payload:
    from google.genai import types

    turns: list[Any] = list(kwargs.get("contents") or ())
    if content is not None:
        turns.append(content)
    turns.append(types.Content(role="user", parts=list(parts)))
    return dict(kwargs, contents=turns)


def reask_genai_tools(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    from google.genai import types

    message = tool_correction(exception)
    first = None
    for candidate in getattr(response, "candidates", None) or ():
        content = getattr(candidate, "content", None)
        if first is None:
            first = content
        errors = []
        for call in google_calls(content):
            reply = types.FunctionResponse(name=call.name, response={"error": message})
            if call_id := getattr(call, "id", None):
                reply.id = call_id
            errors.append(types.Part(function_response=reply))
        if errors:
            return _correction(kwargs, content, *errors)
    return _correction(kwargs, first, types.Part.from_text(text=message))


def reask_genai_structured_outputs(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    from google.genai import types

    previous = candidate_content(response)
    part = types.Part.from_text(
        text=f"Validation Error found:\n{exception}\n"
        "Generate a response that fixes these errors and matches the response model."
    )
    return _correction(kwargs, previous if getattr(previous, "parts", None) else None, part)
