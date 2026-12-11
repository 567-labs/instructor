"""Writer-specific chat formats and tool corrections."""

from __future__ import annotations

from typing import Any

from instructor.v2.core.decorators import _publish
from instructor.v2.core.errors import malformed
from instructor.v2.core.messages import dump_message, optional_message, with_messages
from instructor.v2.core.protocols import Model, Payload, Request, Validation
from instructor.v2.core.providers import Mode
from instructor.v2.core.response_model import _ensure_schema
from instructor.v2.core.streaming import JSONPromptHandler
from instructor.v2.core.tools import function_json
from instructor.v2.core.wire_schema import schema_title
from instructor.v2.providers.openai.handlers import OpenAIHandlerBase
from instructor.v2.providers.openai.schema import prepare_gateway_schema as handle_writer_json
from instructor.v2.providers.openai.schema import set_chat_tools


def _extract_reask_message(response: Any) -> Payload:
    """Best-effort extraction of a message dict for Writer reask flows."""
    if (message := optional_message(response)) is not None:
        try:
            return dict(dump_message(message))
        except Exception:
            return {"role": getattr(message, "role", "assistant"), "content": getattr(message, "content", "")}
    if hasattr(response, "text"):
        return {"role": "assistant", "content": response.text}
    return {"role": "assistant", "content": getattr(response, "content", str(response))}


def reask_writer_tools(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    hint = f"Validation Error found:\n{exception}\nUse tool_calls to fill tool call arguments/name correctly."
    return with_messages(kwargs, _extract_reask_message(response), {"role": "user", "content": hint})


def reask_writer_json(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    hint = f"Correct your JSON response using these errors.\n{exception}"
    return with_messages(kwargs, _extract_reask_message(response), {"role": "user", "content": hint})


def handle_writer_tools(response_model: type[Any], new_kwargs: Payload) -> tuple[type[Any], Payload]:
    """Handle Writer tools mode."""
    set_chat_tools(new_kwargs, (response_model,), "auto")
    return response_model, new_kwargs


class WriterHandlerBase(OpenAIHandlerBase):
    """Shared Writer helpers for OpenAI-compatible streaming responses."""

    _provider = "Writer"
    _bare_streams = True
    _unwrap = False

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        if response_model is None:
            return None, kwargs
        if self.mode == Mode.TOOLS:
            response_model = _ensure_schema(response_model)
            prepare = handle_writer_tools
        else:
            prepare = handle_writer_json
        self._register_streaming_from_kwargs(response_model, kwargs)
        return prepare(response_model, with_messages(kwargs))

    handle_reask = staticmethod(reask_writer_json)


class WriterToolsHandler(WriterHandlerBase):
    handle_reask = staticmethod(reask_writer_tools)
    mode = Mode.TOOLS

    def _parse_completion(self, response: Any, model: Model, validate: Validation) -> Any:
        if not (calls := self._message(response).tool_calls):
            raise malformed(response, self.mode.value, "No tool calls in Writer response")
        return validate.json(model, function_json(response, calls, validate.tool_name or schema_title(model)))


class WriterMDJSONHandler(JSONPromptHandler, WriterHandlerBase):
    mode = Mode.MD_JSON


class WriterJSONSchemaHandler(WriterHandlerBase):
    mode = Mode.JSON_SCHEMA


_HANDLERS, __all__ = _publish(WriterToolsHandler, WriterJSONSchemaHandler, WriterMDJSONHandler)
