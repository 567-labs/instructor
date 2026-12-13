"""Translate and validate AWS Bedrock Converse requests and responses."""

from __future__ import annotations

import base64
import json
import mimetypes
from typing import Any

from typing_extensions import override

from instructor.v2.core.decorators import _publish
from instructor.v2.core.errors import ConfigurationError, malformed, require_complete
from instructor.v2.core.handler import CompletionHandler, CorrectionHandler
from instructor.v2.core.json import extract_json_from_codeblock
from instructor.v2.core.media_http import MAX_IMAGE_BYTES, fetch_remote_content
from instructor.v2.core.messages import tool_correction, with_messages
from instructor.v2.core.protocols import Model, Payload, Request, T, Validation
from instructor.v2.core.providers import Mode
from instructor.v2.core.response_model import _ensure_schema
from instructor.v2.core.tools import class_name, field, named
from instructor.v2.core.wire_schema import default_description, schema_children, schema_instruction, wire_schema
from instructor.v2.dsl.json_tracker import is_json_complete
from instructor.v2.providers.claude import requires_auto_tool_choice

_UNSUPPORTED = {"minimum", "maximum", "multipleOf", "minLength", "maxLength"}


def _strict_node(node: Payload, path: str) -> None:
    prefix = "Bedrock native structured outputs"
    if invalid := _UNSUPPORTED.intersection(node):
        raise ConfigurationError(f"{prefix} do not support the `{min(invalid)}` JSON Schema constraint at {path}.")
    if (n := node.get("minItems")) not in (None, 0, 1):
        raise ConfigurationError(f"{prefix} only support `minItems` values of 0 or 1 at {path}, got {n}.")
    match node:
        case {"additionalProperties": additional} if additional is not None and additional is not False:
            raise ConfigurationError(
                f"{prefix} do not support free-form mappings at {path}. `additionalProperties` must be false."
            )
        case {"type": "object"} | {"properties": _}:
            node["additionalProperties"] = False
    for suffix, child in schema_children(node):
        _strict_node(child, f"{path}.{suffix}")


def _strict_schema(model: Model) -> Payload:
    schema = wire_schema(model)
    _strict_node(schema, "$")
    return schema


def _metadata(model: Model) -> Payload:
    return {"name": model.__name__, "description": model.__doc__ or default_description(model)}


def generate_bedrock_schema(response_model: Model, *, strict: bool = False) -> Payload:
    spec = _metadata(response_model)
    schema = wire_schema(response_model, _strict_schema) if strict else wire_schema(response_model)
    spec["inputSchema"] = {"json": schema}
    if strict:
        spec["strict"] = True
    return {"toolSpec": spec}


def reask_bedrock_json(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    text = f"Correct your JSON ONLY RESPONSE, based on the following errors:\n{exception}"
    return with_messages(kwargs, response["output"]["message"], {"role": "user", "content": [{"text": text}]})


def reask_bedrock_tools(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    message = response["output"]["message"]
    # Converse requires a result for each tool use in the preceding assistant turn.
    hint = tool_correction(exception)
    results = [
        {"toolResult": {"toolUseId": key, "content": [{"text": hint}], "status": "error"}}
        for block in message.get("content", [])
        if (key := (block.get("toolUse") or {}).get("toolUseId"))
    ]
    feedback = results or [{"text": tool_correction(exception, missing=True)}]
    return with_messages(kwargs, message, {"role": "user", "content": feedback})


def _normalize_bedrock_image_format(mime_or_ext: str | None) -> str:
    fmt = (mime_or_ext or "").strip().lower().split("/", 1)[-1].removeprefix("x-")
    return fmt if fmt in {"png", "gif", "webp"} else "jpeg"


def _inline_image(url: str) -> tuple[str | None, bytes]:
    header, comma, data = url[5:].partition(",")
    if not comma:
        raise ValueError("Invalid data URL in image_url.url")
    mime, *options = header.split(";")
    if "base64" not in options:
        raise ValueError("Only base64 data URLs are supported for Bedrock")
    content = base64.b64decode(data)
    if "/" in mime:
        return mime, content
    for name in (option[5:] for option in options if option.startswith("name=")):
        if mime := mimetypes.guess_type(name.strip().strip('"'))[0]:
            break
    return mime, content


def _openai_image_part_to_bedrock(part: Payload, *, remote: bool = True) -> Payload:
    url = field(part.get("image_url"), "url")
    if not url:
        raise ValueError("image_url.url is required for OpenAI-style image parts")
    if url.startswith("data:"):
        mime, content = _inline_image(url)
    elif remote and url.startswith("https://"):
        response = fetch_remote_content(url, max_bytes=MAX_IMAGE_BYTES, timeout=30)
        mime = response.content_type or mimetypes.guess_type(url)[0]
        content = response.content
    else:
        raise ValueError("Unsupported image_url scheme for Bedrock. Use base64 data or native image bytes.")
    return {"image": {"format": _normalize_bedrock_image_format(mime), "source": {"bytes": content}}}


def _converse_block(part: Any, remote: bool) -> Payload:
    if not isinstance(part, dict):
        raise ValueError(f"Unsupported content part for Bedrock: {type(part)}")
    match part:
        case {"type": "text" | "input_text"}:
            return {"text": part.get("text") or part.get("input_text") or ""}
        case {"type": "image_url"}:
            return _openai_image_part_to_bedrock(part, remote=remote)
        case {"type": kind}:
            raise ValueError(f"Unsupported OpenAI-style part type for Bedrock: {kind}")
    if (
        isinstance(part.get("text"), str)
        and len(part) == 1
        or part.keys() & {"toolUse", "toolResult", "cachePoint"}
        or any(isinstance(part.get(key), dict) for key in ("image", "document", "reasoningContent"))
    ):
        return part
    raise ValueError(f"Unsupported dict content for Bedrock: {part}")


def _to_bedrock_content_items(content: Any, *, remote: bool = True) -> list[Payload]:
    if isinstance(content, str):
        return [{"text": content}]
    if not isinstance(content, list):
        raise ValueError(f"Unsupported message content type for Bedrock: {type(content)}")
    return [{"text": part} if isinstance(part, str) else _converse_block(part, remote) for part in content]


# Native nested settings override chat aliases, which override top-level wire keys.
_ALIASES = {"max_tokens": "maxTokens", "top_p": "topP", "stop_sequences": "stopSequences", "stop": "stopSequences"}
_INFERENCE = {k: k for k in ("temperature", *_ALIASES.values())} | _ALIASES


def _prepare_bedrock_converse_kwargs_internal(call_kwargs: Payload) -> Payload:
    """Translate aliases into Converse's two option maps, preserving native settings."""
    options = call_kwargs.copy()
    if "model" in options:
        options.setdefault("modelId", options.pop("model"))
    config = {wire: options.pop(key) for key, wire in _INFERENCE.items() if key in options}
    match call_kwargs.get("stop"):
        case str() as stop:
            config["stopSequences"] = [stop]
        case stop if "stop" in call_kwargs and not isinstance(stop, list):
            del config["stopSequences"]
    if config:
        options["inferenceConfig"] = {**config, **options.get("inferenceConfig", {})}
    if "top_k" in options or "topK" in options:
        top_k = options.pop("top_k", options.pop("topK", None))
        options["additionalModelRequestFields"] = {"top_k": top_k, **options.get("additionalModelRequestFields", {})}

    _converse_messages(options)
    return options


def _converse_messages(options: Payload) -> None:
    system = list(options.pop("system")) if isinstance(options.get("system"), list) else []
    turns = options.get("messages", [] if system else None)
    if isinstance(turns, list):
        options["messages"] = _split_messages(turns, system)
    if system:
        options["system"] = system


def _split_messages(turns: list[Any], system: list[Payload]) -> list[Any]:
    messages = []
    for turn in turns:
        match turn:
            case {"role": "system", "content": str(text)}:
                system.append({"text": text})
            case {"role": "system"}:
                raise ValueError("System message content must be a string for Bedrock")
            case {"content": content}:
                messages.append(dict(turn, content=_to_bedrock_content_items(content, remote=False)))
            case _:
                messages.append(turn)
    return messages


def handle_bedrock_json(response_model: Model | None, new_kwargs: Payload) -> Request:
    options = _prepare_bedrock_converse_kwargs_internal(new_kwargs)
    if response_model is None:
        return None, options
    system = options.get("system") or []
    if not isinstance(system, list):
        raise ValueError("system must be a list of SystemMessage for Bedrock Converse")
    options["system"] = [*system, {"text": schema_instruction(response_model) + "\nOutput only JSON."}]
    return response_model, options


def handle_bedrock_tools(response_model: Model | None, new_kwargs: Payload, *, strict: bool = False) -> Request:
    options = _prepare_bedrock_converse_kwargs_internal(new_kwargs)
    if response_model is None:
        return None, options
    config = options.get("toolConfig") or {}
    choice = config.get("toolChoice")
    if "toolChoice" not in config:
        thinking = (options.get("additionalModelRequestFields") or {}).get("thinking")
        auto = requires_auto_tool_choice(options.get("modelId"), thinking)
        choice = {"auto": {}} if auto else {"tool": {"name": response_model.__name__}}
    tool = generate_bedrock_schema(response_model, strict=strict)
    options["toolConfig"] = {"tools": [tool], "toolChoice": choice}
    return response_model, options


def _output_config(model: Model) -> Payload:
    schema = {"schema": json.dumps(wire_schema(model, _strict_schema)), **_metadata(model)}
    return {"textFormat": {"type": "json_schema", "structure": {"jsonSchema": schema}}}


def handle_bedrock_json_schema(response_model: Model | None, new_kwargs: Payload) -> Request:
    options = _prepare_bedrock_converse_kwargs_internal(new_kwargs)
    if response_model is not None:
        options["outputConfig"] = wire_schema(response_model, _output_config)
    return response_model, options


def _blocks(response: Payload) -> list[Payload]:
    return response.get("output", {}).get("message", {}).get("content", [])


def _extract_bedrock_text(response: Any) -> str:
    match response:
        case dict():
            parts = [b["text"] for b in _blocks(response) if "text" in b]
        case object(text=text):
            return text
        case _:
            raise malformed(response, "BEDROCK_JSON", "Unexpected Bedrock response format: no text attribute found.")
    if not parts:
        raise malformed(response, "BEDROCK_JSON", "Unexpected Bedrock response format: No text content found.")
    if len(parts) == 1:
        return parts[0]
    # Independent answers select the first. Join only fragments.
    candidate = parts[0].strip()
    if candidate.startswith("```") and candidate.endswith("```"):
        candidate = extract_json_from_codeblock(candidate)
    return parts[0] if is_json_complete(candidate) else "".join(parts)


def _extract_bedrock_tool_input(response: Any, response_model: Model, name: str | None = None) -> Payload:
    if not isinstance(response, dict):
        raise malformed(response, "BEDROCK_TOOLS", "Unexpected Bedrock response format: expected dict response.")
    name = class_name(response_model, name)
    calls = [block["toolUse"] for block in _blocks(response) if "toolUse" in block]
    matches = named(calls, name, allow_unnamed=False)
    if len(matches) == 1:
        return matches[0].get("input", {})
    reason = "No tool use found in Bedrock response."
    if matches:
        reason = f"Expected a single call to {name}"
    elif calls:
        reason = f"Tool name mismatch: expected {name}, got {calls[0].get('name')}"
    raise malformed(response, "BEDROCK_TOOLS", reason)


class _Bedrock(CorrectionHandler, CompletionHandler):
    mode: Mode

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        model = _ensure_schema(response_model)
        if self.mode == Mode.MD_JSON:
            return handle_bedrock_json(model, kwargs)
        if self.mode == Mode.JSON_SCHEMA:
            return handle_bedrock_json_schema(model, kwargs)
        return handle_bedrock_tools(model, kwargs, strict=self.mode == Mode.TOOLS_STRICT)

    _reask = staticmethod(reask_bedrock_json)

    @override
    def _decode(
        self, response: Any, model: type[T], validate: Validation, stream: bool | None, *, direct: bool = False
    ) -> T:
        tools = self.mode in (Mode.TOOLS, Mode.TOOLS_STRICT)
        if stream:
            mode = "TOOLS" if tools else self.mode.name
            raise ConfigurationError(f"Streaming is not supported for Bedrock in {mode} mode.")
        require_complete(response, field(response, "stopReason"))
        if tools:
            return validate.decoded(model, _extract_bedrock_tool_input(response, model, validate.tool_name))
        text = _extract_bedrock_text(response)
        if self.mode == Mode.MD_JSON:
            text = extract_json_from_codeblock(text)
        return validate.json(model, text)


class BedrockToolsHandler(_Bedrock):
    _reask = staticmethod(reask_bedrock_tools)
    mode = Mode.TOOLS


class BedrockToolsStrictHandler(BedrockToolsHandler):
    mode = Mode.TOOLS_STRICT


class BedrockMDJSONHandler(_Bedrock):
    mode = Mode.MD_JSON


class BedrockJSONSchemaHandler(_Bedrock):
    mode = Mode.JSON_SCHEMA


_HANDLERS, __all__ = _publish(
    BedrockToolsHandler, BedrockToolsStrictHandler, BedrockMDJSONHandler, BedrockJSONSchemaHandler
)
