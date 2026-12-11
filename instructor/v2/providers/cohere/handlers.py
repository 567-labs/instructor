"""Cohere V1 chat_history and V2 messages share parsing and retry policy."""

from __future__ import annotations

import json
from typing import Any, TypeGuard

from instructor.v2.core.decorators import _publish
from instructor.v2.core.errors import ConfigurationError, ResponseParsingError, check_stop, malformed
from instructor.v2.core.json import extract_json_from_codeblock
from instructor.v2.core.messages import (
    append_system_instruction,
    copy_messages_for_mutation,
    text_from_content_blocks,
    with_messages,
)
from instructor.v2.core.protocols import Model, Payload, Request, Validation
from instructor.v2.core.providers import Mode
from instructor.v2.core.response_model import _ensure_schema
from instructor.v2.core.streaming import TextStream, supports_stream
from instructor.v2.core.wire_schema import wire_schema


def _detect_client_version(kwargs: Payload) -> str:
    if version := kwargs.get("_cohere_client_version"):
        return version
    legacy = "messages" not in kwargs and ("message" in kwargs or "chat_history" in kwargs)
    return "v1" if legacy else "v2"


def _clean(kwargs: Payload) -> Payload:
    kwargs = kwargs.copy()
    kwargs.pop("_cohere_client_version", None)
    kwargs.pop("strict", None)
    if "model_name" in kwargs and "model" not in kwargs:
        kwargs["model"] = kwargs.pop("model_name")
    return kwargs


def _convert_messages_to_cohere_v1(kwargs: Payload) -> Payload:
    kwargs = _clean(kwargs)
    messages = kwargs.pop("messages", ())
    history = list(kwargs.get("chat_history", ()))
    if messages:
        history.extend({"role": item["role"], "message": item["content"]} for item in messages[:-1])
        kwargs["message"] = messages[-1]["content"]
    kwargs["chat_history"] = history
    return kwargs


def _convert_messages_to_cohere_v2(kwargs: Payload) -> Payload:
    kwargs = _clean(kwargs)
    if "messages" in kwargs:
        kwargs["messages"] = copy_messages_for_mutation(kwargs["messages"])
    return kwargs


def _convert_messages(kwargs: Payload) -> Payload:
    """Convert messages based on detected client version."""
    version = _detect_client_version(kwargs)
    if version == "v1":
        return _convert_messages_to_cohere_v1(kwargs)
    return _convert_messages_to_cohere_v2(kwargs)


def _extract_text_from_response(response: Any) -> str:
    if hasattr(response, "text"):
        return response.text
    content = getattr(getattr(response, "message", None), "content", None)
    if content and (text := text_from_content_blocks(content)) is not None:
        return text
    raise malformed(response, "COHERE", f"Could not extract text from Cohere response: {type(response)}")


def _extract_text_from_stream_chunk(chunk: Any, _slots: object = None) -> str | None:
    # Cohere V2 stream events
    chunk_type = getattr(chunk, "type", None)
    if chunk_type == "content-delta":
        delta = getattr(chunk, "delta", None)
        message = getattr(delta, "message", None)
        content = getattr(message, "content", None)
        text = getattr(content, "text", None)
        if text:
            return text

    # Cohere V1 stream events (best-effort)
    return getattr(chunk, "text", None) or None


def _is_max_tokens_end(chunk: Any) -> bool:
    reason = getattr(chunk, "delta", None) if getattr(chunk, "type", None) == "message-end" else chunk
    return check_stop(chunk, getattr(reason, "finish_reason", None))


class CohereHandlerBase(TextStream):
    """Base class for Cohere handlers with shared utilities."""

    mode: Mode
    _lazy = True
    _unwrap = False

    def _create_reask_message(self, response: Any, exception: Exception) -> str:
        """Create a reask message for validation errors."""
        try:
            response_text = _extract_text_from_response(response)
        except ResponseParsingError:
            response_text = str(response)

        return (
            "Correct the following JSON response, based on the errors given below:\n\n"
            f"JSON:\n{response_text}\n\nExceptions:\n{exception}"
        )

    _truncated = staticmethod(_is_max_tokens_end)

    _extract_chunk_json = staticmethod(_extract_text_from_stream_chunk)

    def handle_reask(self, kwargs: Payload, response: Any, exception: Exception) -> Payload:
        hint = self._create_reask_message(response, exception)
        if "messages" in kwargs:
            return with_messages(kwargs, {"role": "user", "content": hint})
        previous = {"role": "user", "message": kwargs.get("message", "")}
        return {**kwargs, "chat_history": [*kwargs.get("chat_history", ()), previous], "message": hint}

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        kwargs = _convert_messages(kwargs)
        model = _ensure_schema(response_model)
        if model is None:
            return None, kwargs
        schema = wire_schema(model)
        if self.mode == Mode.JSON_SCHEMA:
            kwargs["response_format"] = {"type": "json_object", "schema": schema}
        elif self.mode == Mode.TOOLS:
            hint = f"Extract a valid {model.__name__} from the chat history. Respond with JSON only.\n" + json.dumps(
                schema, ensure_ascii=False
            )
            if "messages" in kwargs:
                kwargs["messages"].insert(0, {"role": "user", "content": hint})
            else:
                kwargs.setdefault("chat_history", []).insert(0, {"role": "user", "message": hint})
        else:
            hint = f"Return your answer as JSON in a markdown code block.\nSchema: {json.dumps(schema, indent=2, ensure_ascii=False)}"
            if "messages" not in kwargs:
                kwargs["message"] = f"{kwargs.get('message', '')}\n\n{hint}"
            elif kwargs["messages"]:
                append_system_instruction(kwargs["messages"][-1], hint)
        return model, kwargs

    def _should_parse_streaming(self, response_model: object, stream: bool | None) -> TypeGuard[Model]:
        if not stream:
            return False
        if self.mode != Mode.TOOLS:
            raise ConfigurationError(f"Streaming is not supported for Cohere in {self.mode.name} mode.")
        if not supports_stream(response_model):
            raise ConfigurationError(
                "Streaming is only supported for Iterable or Partial response models in Cohere TOOLS mode."
            )
        return True

    def _parse_completion(self, response: Any, model: Model, validate: Validation) -> Any:
        calls = getattr(response, "tool_calls", None)
        if self.mode == Mode.TOOLS and calls and hasattr(calls[0], "parameters"):
            text = json.dumps(calls[0].parameters)
        else:
            text = _extract_text_from_response(response)
            if self.mode != Mode.JSON_SCHEMA:
                text = extract_json_from_codeblock(text)
        return validate.json(model, text)


class CohereToolsHandler(CohereHandlerBase):
    mode = Mode.TOOLS
    _optional_fence = True


class CohereJSONSchemaHandler(CohereHandlerBase):
    mode = Mode.JSON_SCHEMA


class CohereMDJSONHandler(CohereHandlerBase):
    mode = Mode.MD_JSON


_HANDLERS, __all__ = _publish(CohereToolsHandler, CohereJSONSchemaHandler, CohereMDJSONHandler)
