"""VertexAI v2 mode handlers."""

from __future__ import annotations

from typing import Any, get_origin

from pydantic import BaseModel

from instructor._optional import sdk_attribute
from instructor.v2.core.decorators import _publish
from instructor.v2.core.handler import Context, Model, Payload
from instructor.v2.core.messages import json_correction, tool_correction
from instructor.v2.core.providers import Mode
from instructor.v2.core.wire_schema import wire_schema
from instructor.v2.dsl.parallel import get_types_array
from instructor.v2.providers.gemini.base import (
    GoogleHandler,
    _arguments,
    _call,
    _candidate,
    _response_text,
    append_turns,
)
from instructor.v2.providers.gemini.base import parse_json_text as parse_vertexai_json
from instructor.v2.providers.gemini.utils import (
    _candidate_text,
    _resolve_refs,
    handle_vertexai_json,
    handle_vertexai_parallel_tools,
    handle_vertexai_tools,
)

_SDK_HINT = "vertexai is required for VertexAI handler operations. Install it with: pip install google-cloud-aiplatform"


def _gm() -> Any:
    return sdk_attribute("vertexai.generative_models", required=_SDK_HINT)


def _tool_config_cls() -> Any:
    return sdk_attribute("vertexai.preview.generative_models:ToolConfig", required=_SDK_HINT)


def vertexai_message_parser(message: Payload) -> Any:
    gm = _gm()
    content = message["content"]
    if not isinstance(content, (str, list)):
        raise ValueError("Unsupported message content type")
    parts = []
    for item in [content] if isinstance(content, str) else content:
        if not isinstance(item, (str, gm.Part)):
            raise ValueError(f"Unsupported content type in list: {type(item)}")
        parts.append(gm.Part.from_text(item) if isinstance(item, str) else item)
    return gm.Content(role=message["role"], parts=parts)


def vertexai_message_list_parser(messages: list[Payload]) -> list[Any]:
    return [vertexai_message_parser(message) if isinstance(message, dict) else message for message in messages]


def vertexai_function_response_parser(response: Any, exception: Exception) -> Any:
    gm = _gm()
    call = _call(getattr(_candidate(response), "parts", None) or ())
    error = tool_correction(exception)
    if not getattr(call, "name", None):
        return gm.Content(role="user", parts=[gm.Part.from_text(error)])
    part = gm.Part.from_function_response(name=call.name, response={"content": error})
    return gm.Content(parts=[part])


def reask_vertexai_tools(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    correction = vertexai_function_response_parser(response, exception)
    return append_turns(kwargs, _candidate(response), correction)


def reask_vertexai_json(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    correction = vertexai_message_parser(json_correction(exception, _response_text(response) or ""))
    return append_turns(kwargs, _candidate(response), correction)


def parse_vertexai_tools(response_model: Model, completion: Any, validation_context: Context = None) -> BaseModel:
    """Parse VertexAI function-call responses."""
    tool_call = _arguments(completion, required="VertexAI")
    return response_model.model_validate(dict(tool_call), context=validation_context, strict=False)


def _vertex_schema(model: Model) -> Payload:
    schema = _resolve_refs(model.model_json_schema(), "vertexai")
    return {"type": schema["type"], "properties": schema["properties"], "required": schema.get("required", [])}


def _create_gemini_json_schema(model: Model) -> Payload:
    if get_origin(model) is not None:
        raise TypeError(f"Expected concrete model class, got type hint {model}")
    return wire_schema(model, _vertex_schema)


def _create_vertexai_tool(models: Any) -> Any:
    gm = _gm()
    if get_origin(models) is not None:
        models = list(get_types_array(models))
    elif not isinstance(models, list):
        models = [models]

    return gm.Tool(
        function_declarations=[
            gm.FunctionDeclaration(name=m.__name__, description=m.__doc__, parameters=_create_gemini_json_schema(m))
            for m in models
        ]
    )


def vertexai_process_response(call_kwargs: Payload, model: Any) -> tuple[list[Any], list[Any], Any]:
    config = _tool_config_cls()
    turns = vertexai_message_list_parser(call_kwargs.pop("messages"))
    calling = config.FunctionCallingConfig
    return (turns, [_create_vertexai_tool(model)], config(function_calling_config=calling(mode=calling.Mode.ANY)))


def vertexai_process_json_response(call_kwargs: Payload, model: Model) -> tuple[list[Any], Any]:
    turns = vertexai_message_list_parser(call_kwargs.pop("messages"))
    config = _gm().GenerationConfig(
        response_mime_type="application/json",
        response_schema=_create_gemini_json_schema(model),
        **(call_kwargs.pop("generation_config", None) or {}),
    )
    return turns, config


class VertexAIHandlerBase(GoogleHandler):
    _chunk_text = staticmethod(_candidate_text)

    def _read(self, model: Model, response: Any, context: Context, strict: bool | None) -> Any:
        if self.mode == Mode.MD_JSON:
            return parse_vertexai_json(model, response, context, strict)
        return parse_vertexai_tools(model, response, context)


class VertexAIToolsHandler(VertexAIHandlerBase):
    mode = Mode.TOOLS
    _task_lists = True
    _request = staticmethod(handle_vertexai_tools)
    handle_reask = staticmethod(reask_vertexai_tools)


class VertexAIJSONHandler(VertexAIHandlerBase):
    mode = Mode.MD_JSON
    _request = staticmethod(handle_vertexai_json)
    handle_reask = staticmethod(reask_vertexai_json)


class VertexAIParallelToolsHandler(VertexAIHandlerBase):
    mode = Mode.PARALLEL_TOOLS
    _request = staticmethod(handle_vertexai_parallel_tools)
    handle_reask = staticmethod(reask_vertexai_tools)


_HANDLERS, _names = _publish(VertexAIToolsHandler, VertexAIJSONHandler, VertexAIParallelToolsHandler)
__all__ = [
    "vertexai_function_response_parser",
    "vertexai_message_list_parser",
    "vertexai_message_parser",
    "vertexai_process_json_response",
    "vertexai_process_response",
    *_names,
]
