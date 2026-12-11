"""Translate and validate AWS Bedrock Converse requests and responses."""

from __future__ import annotations

import base64
import json
import mimetypes
from typing import Any, TypeVar

from pydantic import BaseModel

from instructor.v2.core.decorators import _publish
from instructor.v2.core.errors import ConfigurationError, IncompleteOutputException, check_refusal, malformed
from instructor.v2.core.handler import Context, ModeHandler, Model, Payload, Request
from instructor.v2.core.json import extract_json_from_codeblock
from instructor.v2.core.media_http import MAX_IMAGE_BYTES, fetch_remote_content
from instructor.v2.core.messages import tool_correction, with_messages
from instructor.v2.core.protocols import Validation
from instructor.v2.core.providers import Mode
from instructor.v2.core.response_model import _ensure_schema
from instructor.v2.core.wire_schema import default_description, schema_children, schema_instruction, wire_schema
from instructor.v2.dsl.json_tracker import is_json_complete
from instructor.v2.providers.claude import requires_auto_tool_choice

_Model = TypeVar("_Model", bound=BaseModel)
_UNSUPPORTED = {"minimum", "maximum", "multipleOf", "minLength", "maxLength"}


def _strict_schema(model: Model) -> Payload:
    schema = wire_schema(model)
    prefix = "Bedrock native structured outputs"

    def normalize(node: Payload, path: str) -> None:
        if invalid := _UNSUPPORTED.intersection(node):
            raise ConfigurationError(f"{prefix} do not support the `{min(invalid)}` JSON Schema constraint at {path}.")
        if (n := node.get("minItems")) not in (None, 0, 1):
            raise ConfigurationError(f"{prefix} only support `minItems` values of 0 or 1 at {path}, got {n}.")
        additional = node.get("additionalProperties")
        if additional is not None and additional is not False:
            raise ConfigurationError(
                f"{prefix} do not support free-form mappings at {path}. `additionalProperties` must be false."
            )
        if node.get("type") == "object" or "properties" in node:
            node["additionalProperties"] = False
        for suffix, child in schema_children(node):
            normalize(child, f"{path}.{suffix}")

    normalize(schema, "$")
    return schema


def _prepare_bedrock_strict_schema(response_model: Model) -> Payload:
    return wire_schema(response_model, _strict_schema)


def _metadata(model: Model) -> Payload:
    return {"name": model.__name__, "description": model.__doc__ or default_description(model)}


def generate_bedrock_schema(response_model: Model, *, strict: bool = False) -> Payload:
    spec = _metadata(response_model)
    schema = _prepare_bedrock_strict_schema(response_model) if strict else wire_schema(response_model)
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


def _normalize_bedrock_image_format(mime_or_ext: str) -> str:
    fmt = (mime_or_ext or "").strip().lower().split("/", 1)[-1].removeprefix("x-")
    return fmt if fmt in {"png", "gif", "webp"} else "jpeg"


def _openai_image_part_to_bedrock(part: Payload, *, remote: bool = True) -> Payload:
    url = (part.get("image_url") or {}).get("url")
    if not url:
        raise ValueError("image_url.url is required for OpenAI-style image parts")
    if url.startswith("data:"):
        header, comma, data = url[5:].partition(",")
        if not comma:
            raise ValueError("Invalid data URL in image_url.url")
        mime, *options = header.split(";")
        if "base64" not in options:
            raise ValueError("Only base64 data URLs are supported for Bedrock")
        if "/" not in mime:
            for option in options:
                if option.startswith("name="):
                    name = option[5:].strip().strip('"')
                    if mime := mimetypes.guess_type(name)[0]:
                        break
        content = base64.b64decode(data)
    elif remote and url.startswith("https://"):
        response = fetch_remote_content(url, max_bytes=MAX_IMAGE_BYTES, timeout=30)
        mime = response.content_type or mimetypes.guess_type(url)[0]
        content = response.content
    else:
        raise ValueError("Unsupported image_url scheme for Bedrock. Use base64 data or native image bytes.")
    return {"image": {"format": _normalize_bedrock_image_format(mime or ""), "source": {"bytes": content}}}


def _to_bedrock_content_items(content: Any, *, remote: bool = True) -> list[Payload]:
    if isinstance(content, str):
        return [{"text": content}]
    if not isinstance(content, list):
        raise ValueError(f"Unsupported message content type for Bedrock: {type(content)}")

    def convert(part: Any) -> Payload:
        if isinstance(part, str):
            return {"text": part}
        if not isinstance(part, dict):
            raise ValueError(f"Unsupported content part for Bedrock: {type(part)}")
        if "type" in part:
            kind = part["type"]
            if kind in ("text", "input_text"):
                return {"text": part.get("text") or part.get("input_text") or ""}
            if kind == "image_url":
                return _openai_image_part_to_bedrock(part, remote=remote)
            raise ValueError(f"Unsupported OpenAI-style part type for Bedrock: {kind}")
        if (
            isinstance(part.get("text"), str)
            and len(part) == 1
            or part.keys() & {"toolUse", "toolResult", "cachePoint"}
            or any(isinstance(part.get(key), dict) for key in ("image", "document", "reasoningContent"))
        ):
            return part
        raise ValueError(f"Unsupported dict content for Bedrock: {part}")

    return [convert(part) for part in content]


# The first spelling is the wire key. Later spellings override earlier top-level aliases.
_INFERENCE = (("temperature",), ("maxTokens", "max_tokens"), ("topP", "top_p"), ("stopSequences", "stop_sequences"))


def _prepare_bedrock_converse_kwargs_internal(call_kwargs: Payload) -> Payload:
    """Translate aliases into Converse's two option maps, preserving native settings."""
    options = call_kwargs.copy()
    if "model" in options:
        options.setdefault("modelId", options.pop("model"))
    config = {keys[0]: options.pop(k) for keys in _INFERENCE for k in keys if k in options}
    if "stop" in options:
        stop = options.pop("stop")
        if isinstance(stop, (str, list)):
            config["stopSequences"] = [stop] if isinstance(stop, str) else stop
        else:
            config.pop("stopSequences", None)
    if config:
        options["inferenceConfig"] = {**config, **options.get("inferenceConfig", {})}
    if "top_k" in options or "topK" in options:
        top_k = options.pop("top_k", options.pop("topK", None))
        options["additionalModelRequestFields"] = {"top_k": top_k, **options.get("additionalModelRequestFields", {})}

    _converse_messages(options)
    return options


def _converse_messages(options: Payload) -> None:
    system = list(options.pop("system")) if isinstance(options.get("system"), list) else []
    if isinstance(turns := options.get("messages", [] if system else None), list):
        messages = []
        for turn in turns:
            if isinstance(turn, dict) and turn.get("role") == "system":
                if not isinstance(text := turn.get("content"), str):
                    raise ValueError("System message content must be a string for Bedrock")
                system.append({"text": text})
            elif isinstance(turn, dict) and "content" in turn:
                messages.append(dict(turn, content=_to_bedrock_content_items(turn["content"], remote=False)))
            else:
                messages.append(turn)
        options["messages"] = messages
    if system:
        options["system"] = system


def handle_bedrock_json(response_model: Model | None, new_kwargs: Payload) -> Request:
    options = _prepare_bedrock_converse_kwargs_internal(new_kwargs)
    if response_model is not None:
        system = options.get("system") or []
        if not isinstance(system, list):
            raise ValueError("system must be a list of SystemMessage for Bedrock Converse")
        text = schema_instruction(response_model) + "\nOutput only JSON."
        options["system"] = [*system, {"text": text}]
    return response_model, options


def handle_bedrock_tools(response_model: Model | None, new_kwargs: Payload, *, strict: bool = False) -> Request:
    options = _prepare_bedrock_converse_kwargs_internal(new_kwargs)
    if response_model is not None:
        config = options.get("toolConfig") or {}
        if "toolChoice" in config:
            choice = config["toolChoice"]
        else:
            thinking = (options.get("additionalModelRequestFields") or {}).get("thinking")
            auto = requires_auto_tool_choice(options.get("modelId"), thinking)
            choice = {"auto": {}} if auto else {"tool": {"name": response_model.__name__}}
        options["toolConfig"] = {
            "tools": [generate_bedrock_schema(response_model, strict=strict)],
            "toolChoice": choice,
        }
    return response_model, options


def _output_config(model: Model) -> Payload:
    schema = {"schema": json.dumps(_prepare_bedrock_strict_schema(model)), **_metadata(model)}
    return {"textFormat": {"type": "json_schema", "structure": {"jsonSchema": schema}}}


def handle_bedrock_json_schema(response_model: Model | None, new_kwargs: Payload) -> Request:
    options = _prepare_bedrock_converse_kwargs_internal(new_kwargs)
    if response_model is not None:
        options["outputConfig"] = wire_schema(response_model, _output_config)
    return response_model, options


def _blocks(response: Payload) -> list[Payload]:
    return response.get("output", {}).get("message", {}).get("content", [])


def _extract_bedrock_text(response: Any) -> str:
    if not isinstance(response, dict):
        if hasattr(response, "text"):
            return response.text
        raise malformed(response, "BEDROCK_JSON", "Unexpected Bedrock response format: no text attribute found.")
    parts = [b["text"] for b in _blocks(response) if "text" in b]
    if not parts:
        raise malformed(response, "BEDROCK_JSON", "Unexpected Bedrock response format: No text content found.")
    if len(parts) == 1:
        return parts[0]
    # Independent answers select the first. Join only fragments.
    candidate = parts[0].strip()
    if candidate.startswith("```") and candidate.endswith("```"):
        candidate = extract_json_from_codeblock(candidate)
    return parts[0] if is_json_complete(candidate) else "".join(parts)


def _extract_bedrock_tool_input(response: Any, response_model: Model) -> Payload:
    reason = "Unexpected Bedrock response format: expected dict response."
    if isinstance(response, dict):
        reason = "No tool use found in Bedrock response."
        name = response_model.__name__
        possible = [block["toolUse"] for block in _blocks(response) if "toolUse" in block]
        calls = [c for c in possible if c.get("name") == name]
        if len(calls) == 1:
            return calls[0].get("input", {})
        if calls:
            reason = f"Expected a single call to {name}"
        elif possible:
            reason = f"Tool name mismatch: expected {name}, got {possible[0].get('name')}"
    raise malformed(response, "BEDROCK_TOOLS", reason)


class _Bedrock(ModeHandler):
    mode: Mode

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        model = _ensure_schema(response_model)
        if self.mode == Mode.MD_JSON:
            return handle_bedrock_json(model, kwargs)
        if self.mode == Mode.JSON_SCHEMA:
            return handle_bedrock_json_schema(model, kwargs)
        return handle_bedrock_tools(model, kwargs, strict=self.mode == Mode.TOOLS_STRICT)

    handle_reask = staticmethod(reask_bedrock_json)

    def parse_response(
        self,
        response: Any,
        response_model: type[_Model],
        validation_context: Context = None,
        strict: bool | None = None,
        stream: bool = False,
        is_async: bool = False,  # noqa: ARG002
    ) -> _Model:
        tools = self.mode in (Mode.TOOLS, Mode.TOOLS_STRICT)
        if stream:
            mode = "TOOLS" if tools else self.mode.name
            raise ConfigurationError(f"Streaming is not supported for Bedrock in {mode} mode.")
        reason = response.get("stopReason") if isinstance(response, dict) else None
        check_refusal(response, reason)
        if reason == "max_tokens":
            raise IncompleteOutputException(last_completion=response)
        if tools:
            payload = _extract_bedrock_tool_input(response, response_model)
            return Validation(validation_context, strict).python(response_model, payload)
        text = _extract_bedrock_text(response)
        if self.mode == Mode.MD_JSON:
            text = extract_json_from_codeblock(text)
        return Validation(validation_context, strict).json(response_model, text)


class BedrockToolsHandler(_Bedrock):
    handle_reask = staticmethod(reask_bedrock_tools)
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
