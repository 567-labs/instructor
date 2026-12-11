"""Mistral tool, structured output and Markdown handlers."""

from __future__ import annotations

from typing import Any

from instructor.v2.core.decorators import _publish
from instructor.v2.core.errors import malformed
from instructor.v2.core.messages import convert_messages as convert_messages_v1
from instructor.v2.core.messages import optional_message as _first_choice_message
from instructor.v2.core.messages import reask_tools, tool_correction, with_messages
from instructor.v2.core.protocols import Model, Payload, Request, Validation
from instructor.v2.core.providers import Mode
from instructor.v2.core.streaming import JSONPromptHandler
from instructor.v2.core.tools import function_json
from instructor.v2.core.wire_schema import schema_title
from instructor.v2.dsl.parallel import ParallelBase as ParallelBase
from instructor.v2.dsl.parallel import function_arguments
from instructor.v2.dsl.simple_type import AdapterBase as AdapterBase
from instructor.v2.providers._chat import ChatHandler
from instructor.v2.providers.openai.schema import set_chat_tools

_MEDIA_MODES = {Mode.TOOLS: Mode.MISTRAL_TOOLS, Mode.JSON_SCHEMA: Mode.MISTRAL_STRUCTURED_OUTPUTS}


class MistralHandlerBase(ChatHandler):
    def handle_reask(self, kwargs: Payload, response: Any, exception: Exception) -> Payload:
        message = _first_choice_message(response)
        correction = {"role": "user", "content": tool_correction(exception)}
        if message is None:
            return with_messages(kwargs, correction)
        return with_messages(kwargs, {"role": "assistant", "content": message.content}, correction)

    _provider = "Mistral"
    _require_choice_message = ChatHandler._message

    def convert_messages(self, messages: list[Payload], autodetect_images: bool = False) -> list[Payload]:
        """Convert messages for Mistral-compatible multimodal payloads."""
        target_mode = _MEDIA_MODES.get(self.mode, Mode.MD_JSON)
        return convert_messages_v1(messages, target_mode, autodetect_images=autodetect_images)


class MistralToolsHandler(MistralHandlerBase):
    """Handler for Mistral TOOLS mode."""

    mode = Mode.TOOLS

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        kwargs = with_messages(kwargs)
        if response_model is None:
            return None, kwargs
        model, parallel = self._prepare_tool_model(response_model, kwargs)
        models = ParallelBase._resolve(model).models if parallel else (model,)
        set_chat_tools(kwargs, models, "any")
        return model, kwargs

    handle_reask = staticmethod(reask_tools)

    def _parse_completion(self, response: Any, model: Model, validate: Validation) -> Any:
        message = self._require_choice_message(response)
        calls = getattr(message, "tool_calls", None) or []
        if self._parallel(model):
            values = ParallelBase._resolve(model).validate_calls(
                function_arguments(calls), response, self.mode, validate.context, validate.strict
            )
            return iter(values)
        if not calls:
            raise malformed(response, self.mode.name, "No tool calls found in Mistral response")
        return validate.json(model, function_json(response, calls, validate.tool_name or schema_title(model)))


class MistralJSONSchemaHandler(MistralHandlerBase):
    """Handler for Mistral structured outputs (JSON_SCHEMA mode)."""

    mode = Mode.JSON_SCHEMA

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        self._register_streaming_from_kwargs(response_model, kwargs)
        if response_model is None:
            return None, kwargs
        from mistralai.extra import response_format_from_pydantic_model

        kwargs = with_messages(kwargs)
        kwargs["response_format"] = response_format_from_pydantic_model(response_model)
        kwargs.pop("tools", None)
        kwargs.pop("tool_choice", None)
        return response_model, kwargs


class MistralMDJSONHandler(JSONPromptHandler, MistralHandlerBase):
    """Handler for MD_JSON mode - extract JSON from markdown code blocks."""

    _group_candidates = True
    mode = Mode.MD_JSON


_HANDLERS, __all__ = _publish(MistralToolsHandler, MistralJSONSchemaHandler, MistralMDJSONHandler)
