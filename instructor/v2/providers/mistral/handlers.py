"""Mistral tool, structured output and Markdown handlers."""

from __future__ import annotations

from typing import Any

from instructor.v2.core.decorators import _publish
from instructor.v2.core.messages import convert_messages as convert_messages_v1
from instructor.v2.core.messages import reask_tools, replay_chat, tool_correction, with_messages
from instructor.v2.core.protocols import Model, Payload, Request, Validation
from instructor.v2.core.providers import Mode
from instructor.v2.core.streaming import JSONPromptHandler
from instructor.v2.core.utils import _unseen
from instructor.v2.core.wire_schema import Schema, schema_children, wire_schema
from instructor.v2.dsl.parallel import ParallelBase as ParallelBase
from instructor.v2.dsl.parallel import function_arguments
from instructor.v2.dsl.simple_type import AdapterBase as AdapterBase
from instructor.v2.providers._chat import ChatHandler
from instructor.v2.providers.openai.schema import set_chat_tools

_MEDIA_MODES = {Mode.TOOLS: Mode.MISTRAL_TOOLS, Mode.JSON_SCHEMA: Mode.MISTRAL_STRUCTURED_OUTPUTS}


class MistralHandlerBase(ChatHandler):
    @staticmethod
    def _reask(kwargs: Payload, response: Any, exception: Exception) -> Payload:
        return replay_chat(kwargs, response, tool_correction(exception))

    _provider = "Mistral"
    _require_choice_message = ChatHandler._message

    def convert_messages(self, messages: list[Payload], autodetect_images: bool = False) -> list[Payload]:
        """Convert messages for Mistral-compatible multimodal payloads."""
        target_mode = _MEDIA_MODES.get(self.mode, Mode.MD_JSON)
        return convert_messages_v1(messages, target_mode, autodetect_images=autodetect_images)


class MistralToolsHandler(MistralHandlerBase):
    mode = Mode.TOOLS
    _reask = staticmethod(reask_tools)
    _missing_tool = "No tool calls found in Mistral response"

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        kwargs = with_messages(kwargs)
        if response_model is None:
            return None, kwargs
        model, parallel = self._prepare_tool_model(response_model, kwargs)
        models = ParallelBase._resolve(model).models if parallel else (model,)
        set_chat_tools(kwargs, models, "any")
        return model, kwargs

    def _parse_parallel(self, response: Any, model: Any, validate: Validation) -> Any:
        calls = getattr(self._message(response), "tool_calls", None) or []
        values = ParallelBase._resolve(model).validate_calls(
            function_arguments(calls), response, self.mode, validate.context, validate.strict
        )
        return iter(values)


def _strict_schema(model: Model) -> Schema:
    schema = wire_schema(model)
    pending = [schema]
    for node in _unseen(pending):
        if node.get("type") == "object":
            node["additionalProperties"] = False
        pending.extend(child for _, child in schema_children(node))
    return schema


def mistral_response_format(model: Model) -> Schema:
    """Keep optional fields and literal examples intact when closing schema objects."""
    spec = {"name": model.__name__, "schema": wire_schema(model, _strict_schema), "strict": True}
    return {"type": "json_schema", "json_schema": spec}


class MistralJSONSchemaHandler(MistralHandlerBase):
    mode = Mode.JSON_SCHEMA

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        self._register_streaming_from_kwargs(response_model, kwargs)
        if response_model is None:
            return None, kwargs
        kwargs = with_messages(kwargs)
        kwargs["response_format"] = mistral_response_format(response_model)
        kwargs.pop("tools", None)
        kwargs.pop("tool_choice", None)
        return response_model, kwargs


class MistralMDJSONHandler(JSONPromptHandler, MistralHandlerBase):
    _group_candidates = True
    mode = Mode.MD_JSON


_HANDLERS, __all__ = _publish(MistralToolsHandler, MistralJSONSchemaHandler, MistralMDJSONHandler)
