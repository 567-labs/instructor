"""xAI tools, parallel tools, native schema and Markdown handlers."""

from __future__ import annotations

import json
from collections.abc import Callable, Generator
from functools import partial
from typing import Any, cast

from pydantic import BaseModel

from instructor.v2.core.decorators import _publish
from instructor.v2.core.errors import check_stop
from instructor.v2.core.function_calls import _validate_model_from_json
from instructor.v2.core.json import extract_json_from_codeblock
from instructor.v2.core.messages import json_correction, tool_correction, with_messages
from instructor.v2.core.protocols import Model, Payload, Request, Validation
from instructor.v2.core.providers import Mode
from instructor.v2.core.response_model import _ensure_schema
from instructor.v2.core.streaming import JSONPromptHandler
from instructor.v2.core.tools import function_json
from instructor.v2.core.wire_schema import _derived_schema, wire_schema
from instructor.v2.dsl.parallel import ParallelBase as ParallelBase
from instructor.v2.dsl.parallel import function_arguments
from instructor.v2.dsl.simple_type import AdapterBase as AdapterBase
from instructor.v2.providers._chat import ChatHandler, _ChatStream
from instructor.v2.providers._clients import client_exports

__getattr__ = client_exports(globals(), xchat="xai_sdk:chat")


def _part(part: Any, chat: Any) -> Any:
    match part:
        case {"type": "text", "text": str(text)}:
            return chat.text(text)
        case {"type": "image_url", "image_url": {"url": str(url)} as image}:
            return chat.image(url, detail=image.get("detail", "auto"))
    raise ValueError("Only string content supported outside typed xAI text and image blocks")


def _convert_messages_with_chat(messages: list[Payload], chat: Any) -> list[Any]:
    if chat is None:
        raise ImportError("xai_sdk is required for xAI provider")
    converted = []
    for message in messages:
        role, content = message["role"], message.get("content", "")
        if not isinstance(content, str) and (role == "tool" or not isinstance(content, list) or not content):
            raise ValueError("Only string content supported for bare xAI messages and tool results")
        if role == "tool":
            converted.append(chat.tool_result(content))
        elif role in ("user", "assistant", "system"):
            parts = [_part(p, chat) for p in content] if isinstance(content, list) else [chat.text(content)]
            converted.append(getattr(chat, role)(*parts))
        else:
            raise ValueError(f"Unsupported role: {role}")
    return converted


def _convert_messages(messages: list[Payload]) -> list[Any]:
    return _convert_messages_with_chat(messages, __getattr__("xchat"))


def reask_xai_json(kwargs: Payload, response: Any, exception: Exception):
    """Handle reask for xAI JSON mode when validation fails."""
    kwargs["messages"].append(json_correction(exception, response))
    return kwargs.copy()


def reask_xai_tools(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    """Legacy direct callers share the list. The retry loop isolates it first."""
    kwargs["messages"].extend(
        [{"role": "assistant", "content": str(response)}, {"role": "user", "content": tool_correction(exception)}]
    )
    return kwargs.copy()


def _tool(model: Model, *, parallel: bool = False) -> Payload:
    schema = wire_schema(model)
    name = schema.get("title", model.__name__) if parallel else model.__name__
    return {"name": name, "description": model.__doc__ or "", "parameters": schema}


def handle_xai_json(response_model: Model | None, new_kwargs: Payload) -> Request:
    new_kwargs["x_messages"] = _convert_messages(new_kwargs.get("messages", []))
    for field in ("max_retries", "context", "hooks"):
        new_kwargs.pop(field, None)
    return response_model, new_kwargs


def handle_xai_tools(response_model: Model | None, new_kwargs: Payload) -> Request:
    handle_xai_json(response_model, new_kwargs)
    if response_model is not None:
        new_kwargs["tool"] = __getattr__("xchat").tool(**_tool(response_model))
    return response_model, new_kwargs


def _response_text(response: Any) -> str:
    if text := getattr(response, "text", None):
        return str(text)
    content = getattr(response, "content", None)
    if isinstance(content, str):
        return content
    return str(content[0]) if isinstance(content, list) and content else ""


def _outputs(event: Any) -> Generator[Any]:
    # xAI renamed protobuf field 2 to outputs. SDK wrappers expose choices or a single response.
    for output in getattr(event, "outputs", None) or getattr(event, "choices", None) or (event,):
        part = getattr(output, "delta", getattr(output, "message", None))
        if getattr(part, "role", None) in (None, 0, 2, "assistant"):  # unset or ROLE_ASSISTANT
            yield output


def _truncated(event: Any) -> bool:
    # Native samples and stream pairs expose a name. Protobuf chunks use the wire enum value.
    response = event[0] if isinstance(event, tuple) and event else event
    limited = False
    for output in _outputs(response):
        reason = getattr(output, "finish_reason", None)
        limited |= check_stop(event, "REASON_TIME_LIMIT" if reason == 5 else reason)
        limited |= reason in ("REASON_MAX_LEN", "REASON_MAX_CONTEXT", 1, 2)
    return limited


class _Snapshots(_ChatStream):
    """Subtract the previous cumulative arguments of the same tool slot only."""

    def __init__(self, *args: Any):
        super().__init__(*args)
        self.previous: dict[int, str] = {}
        self.slots: dict[str, int] = {}

    def feed(self, chunk: Any) -> Generator[str]:
        if _truncated(chunk) and (self.require_complete or not self.single_model):
            self.incomplete_chunk = chunk
        native = isinstance(chunk, tuple)
        if native:
            response, delta = chunk
            parts = (response if self.mode is Mode.TOOLS else delta,)
        else:
            parts = (getattr(output, "delta", output) for output in _outputs(chunk))
        for part in parts:
            if self.mode in (Mode.JSON_SCHEMA, Mode.MD_JSON):
                if text := getattr(part, "content", None):
                    yield from self.content(text)
            elif self.mode == Mode.TOOLS:
                yield from self._calls(part, native)

    def _calls(self, part: Any, native: bool) -> Generator[str]:
        for position, call in enumerate(getattr(part, "tool_calls", None) or ()):
            slot = getattr(call, "index", None)
            if slot is None:
                slot = position
                if identity := getattr(call, "id", None):
                    slot = self.slots.setdefault(identity, position)
            function = getattr(call, "function", None)
            if function is None or not self._accepted(slot, function):
                continue
            value = getattr(function, "arguments", None)
            if not value and not (native and isinstance(value, dict)):
                continue
            if isinstance(value, dict):
                value = json.dumps(value)
            delta = value.removeprefix(self.previous.get(slot, ""))
            self.previous[slot] = value
            if delta:
                yield from self.fragment(slot, delta)


class XAIHandlerBase(ChatHandler):
    _provider = "xAI"
    _stream = _Snapshots
    _lazy = True
    _truncated = staticmethod(_truncated)
    _reask = staticmethod(reask_xai_json)

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        if response_model is None:
            return None, kwargs
        request = with_messages(kwargs)
        if self.mode is Mode.TOOLS:
            response_model = _ensure_schema(response_model)
            request["_xai_tool"] = _tool(response_model)
        else:
            request["_xai_json_schema"] = {"schema": wire_schema(response_model), "name": response_model.__name__}
        self._register_streaming_from_kwargs(response_model, kwargs)
        return response_model, request

    def _parse_completion(self, response: Any, model: Model, validate: Validation) -> Any:
        if self.mode is Mode.JSON_SCHEMA and isinstance(response, tuple) and len(response) == 2:
            if isinstance(response[1], BaseModel):
                return response[1]
        text = _payload(response, self.mode, validate.tool_name or model.__name__)
        if validate.strict is None:
            return validate.json(model, text)
        return _validate_model_from_json(model, text, validate.context, validate.strict)


def _payload(response: Any, mode: Mode, name: str) -> str:
    if mode == Mode.TOOLS and (calls := getattr(response, "tool_calls", None)):
        return function_json(response, calls, name)
    if text := _response_text(response):
        return text if mode == Mode.JSON_SCHEMA else extract_json_from_codeblock(text)
    error = {
        Mode.TOOLS: "No tool calls returned from xAI and no text content available. Response",
        Mode.JSON_SCHEMA: "Could not parse xAI response",
        Mode.MD_JSON: "Could not extract JSON from xAI response",
    }[mode]
    raise ValueError(f"{error}: {response}")


class XAIToolsHandler(XAIHandlerBase):
    mode = Mode.TOOLS
    _reask = staticmethod(reask_xai_tools)


class XAIParallelToolsHandler(XAIToolsHandler):
    mode = Mode.PARALLEL_TOOLS

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        if response_model is None:
            return None, kwargs

        hint, _ = self._prepare_tool_model(response_model, kwargs, explicit=True)
        parallel = ParallelBase._resolve(hint)
        request = with_messages(kwargs)
        request["_xai_tools"] = [{"type": "function", "function": _tool(m, parallel=True)} for m in parallel.models]
        return cast(Model, parallel), request

    def _parse_completion(self, response: Any, model: Model, validate: Validation) -> Any:
        calls = function_arguments(getattr(response, "tool_calls", None) or ())
        results = ParallelBase._resolve(model).validate_calls(
            calls, response, self.mode, validate.context, validate.strict
        )
        return iter([self._finalize_parsed_result(type(item), response, item) for item in results])


class XAIJSONSchemaHandler(XAIHandlerBase):
    mode = Mode.JSON_SCHEMA
    supports_schema_strict = True

    @staticmethod
    def _finalize_parsed_result(response_model: Model | ParallelBase, response: Any, parsed: Any) -> Any:
        raw = response[0] if isinstance(response, tuple) else response
        return XAIHandlerBase._finalize_parsed_result(response_model, raw, parsed)


def _md_instruction(model: Model) -> str:
    schema = json.dumps(model.model_json_schema(), indent=2, ensure_ascii=False)
    return f"Return your answer as JSON matching this json_schema. Schema: {schema}"


class XAIMDJSONHandler(JSONPromptHandler, XAIHandlerBase):
    """xAI needs its assistant and user turns kept separate."""

    mode = Mode.MD_JSON
    _merge_messages = False
    _group_candidates = True
    _instruction: Callable[[Model], str] = staticmethod(partial(_derived_schema, build=_md_instruction))


_HANDLERS, _names = _publish(XAIToolsHandler, XAIParallelToolsHandler, XAIJSONSchemaHandler, XAIMDJSONHandler)
__all__ = ["handle_xai_json", "handle_xai_tools", "reask_xai_json", "reask_xai_tools", *_names]
