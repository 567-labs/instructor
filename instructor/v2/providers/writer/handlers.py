"""Writer-specific chat formats and tool corrections."""

from __future__ import annotations

from typing import Any

from instructor.v2.core.decorators import _publish
from instructor.v2.core.messages import optional_message, replay_chat, with_messages
from instructor.v2.core.protocols import Model, Payload, Request
from instructor.v2.core.providers import Mode
from instructor.v2.core.response_model import _ensure_schema
from instructor.v2.core.streaming import JSONPromptHandler
from instructor.v2.providers.openai.handlers import OpenAIHandlerBase
from instructor.v2.providers.openai.schema import prepare_gateway_schema as handle_writer_json
from instructor.v2.providers.openai.schema import set_chat_tools


def _replay(kwargs: Payload, response: Any, hint: str, *, tools: bool = False) -> Payload:
    if optional_message(response) is None:
        content = response.text if hasattr(response, "text") else getattr(response, "content", None)
        if content is not None:
            return with_messages(kwargs, {"role": "assistant", "content": content}, {"role": "user", "content": hint})
    return replay_chat(kwargs, response, hint, tools=tools)


def reask_writer_tools(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    hint = f"Validation Error found:\n{exception}\nUse tool_calls to fill tool call arguments/name correctly."
    return _replay(kwargs, response, hint, tools=True)


def reask_writer_json(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    hint = f"Correct your JSON response using these errors.\n{exception}"
    return _replay(kwargs, response, hint)


def handle_writer_tools(response_model: type[Any], new_kwargs: Payload) -> tuple[type[Any], Payload]:
    """Handle Writer tools mode."""
    set_chat_tools(new_kwargs, (response_model,), "auto")
    return response_model, new_kwargs


class WriterHandlerBase(OpenAIHandlerBase):
    """Shared Writer helpers for OpenAI-compatible streaming responses."""

    _provider = "Writer"
    _unwrap = False

    # A Writer completion has choices. Only a bare stream inherits a legacy model marker.
    _implicit_stream = staticmethod(lambda response: False if hasattr(response, "choices") else None)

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

    _reask = staticmethod(reask_writer_json)


class WriterToolsHandler(WriterHandlerBase):
    _reask = staticmethod(reask_writer_tools)
    mode = Mode.TOOLS

    _missing_tool = "No tool calls in Writer response"


class WriterMDJSONHandler(JSONPromptHandler, WriterHandlerBase):
    mode = Mode.MD_JSON


class WriterJSONSchemaHandler(WriterHandlerBase):
    mode = Mode.JSON_SCHEMA


_HANDLERS, __all__ = _publish(WriterToolsHandler, WriterJSONSchemaHandler, WriterMDJSONHandler)
