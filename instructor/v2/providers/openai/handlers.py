"""OpenAI Chat and Responses handlers, also used by compatible gateways."""

from __future__ import annotations

import inspect as inspect
import json
import logging
from typing import Any, cast

from instructor.v2.core.decorators import _publish
from instructor.v2.core.errors import malformed
from instructor.v2.core.handler import Context, Model, Payload, Request
from instructor.v2.core.messages import convert_messages as convert_messages_v1
from instructor.v2.core.messages import reask_tools, replay_chat, tool_correction, with_messages
from instructor.v2.core.openai_endpoints import OPENAI_ENDPOINTS, _protocol
from instructor.v2.core.provider_specs import PROVIDER_SPECS
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.core.registry import ModeHandlers
from instructor.v2.core.response_model import _ensure_schema
from instructor.v2.core.streaming import JSONPromptHandler
from instructor.v2.core.wire_schema import wire_schema
from instructor.v2.dsl.parallel import ParallelBase as ParallelBase
from instructor.v2.dsl.simple_type import AdapterBase as AdapterBase
from instructor.v2.providers._chat import ChatHandler
from instructor.v2.providers.openai._responses import response_json, response_tool
from instructor.v2.providers.openai.schema import function_tool, responses_tool, set_chat_tools, strict_json_schema

logger = logging.getLogger("instructor")


# OpenRouter overrides only JSON_SCHEMA. The registry owns all other capabilities.
OPENAI_COMPAT_PROVIDERS = [
    p
    for p, spec in PROVIDER_SPECS.items()
    if p not in OPENAI_ENDPOINTS and (spec.handler_module == __name__ or p is Provider.OPENROUTER)
]
OPENAI_JSON_SCHEMA_PROVIDERS = [p for p in OPENAI_COMPAT_PROVIDERS if p is not Provider.OPENROUTER]
OPENAI_PARALLEL_TOOL_PROVIDERS = [
    p for p in OPENAI_COMPAT_PROVIDERS if Mode.PARALLEL_TOOLS in PROVIDER_SPECS[p].supported_modes
]


def _filter_responses_tool_calls(output_items: list[Any]) -> list[Any]:
    return [
        item
        for item in output_items
        if (kind := getattr(item, "type", None)) in ("function_call", "tool_call")
        or (kind is None and hasattr(item, "arguments"))
    ]


def _format_responses_tool_call_details(tool_call: Any) -> str:
    name = getattr(tool_call, "name", None)
    identifier = next((ref for k in ("id", "call_id", "tool_call_id") if (ref := getattr(tool_call, k, None))), None)
    details = ", ".join(f"{key}={value}" for key, value in (("name", name), ("id", identifier)) if value)
    return f" (tool call {details})" if details else ""


def _ensure_text_format_config(new_kwargs: Payload, response_model: type[Any], parameters_schema: Payload) -> None:
    strict = new_kwargs.pop("strict", True)
    desired = {"type": "json_schema", "name": response_model.__name__, "strict": strict, "schema": parameters_schema}
    text = new_kwargs.get("text")
    if not isinstance(text, dict):
        text = {}
    if text.get("format") != desired:
        if isinstance(text.get("format"), dict):
            logger.debug("Overriding user-provided text.format with the structured tool schema")
        new_kwargs["text"] = {**text, "format": desired}


def reask_responses_tools(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    """Correct only the structured response, never a caller tool's arguments."""
    options = kwargs.get("text")
    fmt = options.get("format") if isinstance(options, dict) else None
    target = fmt.get("name") if isinstance(fmt, dict) else None
    if not target and (tools := kwargs.get("tools")):
        target = tools[-1].get("name")
    text = tool_correction(exception)
    corrections = []
    for call in _filter_responses_tool_calls(getattr(response, "output", None) or []):
        if target and getattr(call, "name", None) not in (None, target):
            continue
        args = getattr(call, "arguments", "")
        missing = not args or (isinstance(args, str) and args.strip() in {"", "{}"})
        suffix = (
            ". You MUST populate ALL required fields. Do not return empty arguments." if missing else f" with {args}"
        )
        corrections.append(text + suffix + _format_responses_tool_call_details(call))
    if not corrections:
        corrections.append(f"{text}. Return the {target} result." if target else text)
    return with_messages(kwargs, *({"role": "user", "content": hint} for hint in corrections))


def reask_md_json(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    text = f"Correct your JSON ONLY RESPONSE, based on the following errors:\n{exception}"
    return replay_chat(kwargs, response, text)


def reask_default(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    text = f"Recall the function correctly, fix the errors, exceptions found\n{exception}"
    return replay_chat(kwargs, response, text)


def handle_openrouter_structured_outputs(response_model: type[Any], new_kwargs: Payload) -> tuple[type[Any], Payload]:
    """OpenAI and OpenRouter share the named JSON Schema envelope."""
    model = cast(Model, _ensure_schema(response_model))
    definition: Payload = {"name": model.__name__}
    if new_kwargs.pop("strict", True):
        definition.update(schema=wire_schema(model, strict_json_schema), strict=True)
    else:
        definition["schema"] = wire_schema(model)
    new_kwargs["response_format"] = {"type": "json_schema", "json_schema": definition}
    return model, new_kwargs


_prepare_json_schema = handle_openrouter_structured_outputs


class OpenAIHandlerBase(ChatHandler):
    handle_reask = staticmethod(reask_md_json)

    def convert_messages(self, messages: list[Payload], autodetect_images: bool = False) -> list[Payload]:
        return convert_messages_v1(messages, self.mode, autodetect_images=autodetect_images)

    def _extract_tool_call_json(self, response: Any) -> str:
        message = self._message(response)
        refusal = getattr(message, "refusal", None)
        if refusal is not None:
            raise AssertionError(f"Unable to generate a response due to {refusal}")
        calls = getattr(message, "tool_calls", None)
        function = calls[0].function if calls else getattr(message, "function_call", None)
        if function is None:
            raise malformed(response, "TOOLS", "No tool calls or function call found in response")
        args = getattr(function, "arguments", None)
        if args is None:
            raise malformed(response, "TOOLS", "Tool call arguments missing in response")
        if isinstance(args, str):
            return args
        try:
            return json.dumps(args)
        except TypeError as exc:
            raise malformed(response, "TOOLS", "Tool call arguments must be JSON-serializable") from exc


class OpenAIToolsHandler(OpenAIHandlerBase):
    supports_schema_strict = True
    mode = Mode.TOOLS

    def prepare_request(self, response_model: Any, kwargs: Payload) -> tuple[Any, Payload]:
        explicit = self.mode == Mode.PARALLEL_TOOLS
        if response_model is None:
            return None, kwargs if explicit else with_messages(kwargs)
        request = with_messages(kwargs)
        model, parallel = self._prepare_tool_model(response_model, request, explicit)
        strict = request.pop("strict", False)
        if parallel:
            calls = ParallelBase._resolve(model)
            set_chat_tools(request, calls.models, "auto", strict)
            return calls if explicit else model, request
        set_chat_tools(request, (model,), strict=strict)
        return model, request

    handle_reask = staticmethod(reask_tools)

    def _parse_completion(self, response: Any, model: Model, context: Context, strict: bool | None) -> Any:
        if self.mode is Mode.PARALLEL_TOOLS or self._parallel(model):
            return ParallelBase._resolve(model).from_response(response, self.mode, context, strict)
        return model.model_validate_json(self._extract_tool_call_json(response), context=context, strict=strict)


class OpenAIJSONSchemaHandler(OpenAIHandlerBase):
    supports_schema_strict = True
    mode = Mode.JSON_SCHEMA

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        if response_model is None:
            return None, kwargs

        model, prepared = _prepare_json_schema(response_model, with_messages(kwargs))
        self._register_streaming_from_kwargs(model, prepared)
        return model, prepared


class OpenAIJSONHandler(JSONPromptHandler, OpenAIHandlerBase):
    mode = Mode.JSON

    _markdown = False


class OpenAIMDJSONHandler(JSONPromptHandler, OpenAIHandlerBase):
    _group_candidates = True
    mode = Mode.MD_JSON


class OpenAIParallelToolsHandler(OpenAIToolsHandler):
    mode = Mode.PARALLEL_TOOLS


def _responses_options(kwargs: Payload) -> Payload:
    request = with_messages(kwargs)
    if tools := request.get("tools"):
        request["tools"] = [response_tool(tool) for tool in tools]
    if "tool_choice" in request:
        request["tool_choice"] = response_tool(request["tool_choice"])
    # Explicit Responses options take precedence over Chat aliases.
    for key in ("max_completion_tokens", "max_tokens"):
        if (limit := request.pop(key, None)) is not None:
            request.setdefault("max_output_tokens", limit)
    for key, group, field in (("reasoning_effort", "reasoning", "effort"), ("verbosity", "text", "verbosity")):
        if (value := request.pop(key, None)) is not None:
            request[group] = {field: value, **(request.get(group) or {})}
    if request.get("conversation") and request.get("previous_response_id"):
        raise ValueError("Use either conversation or previous_response_id for a Responses request")
    return request


def _reask_response_text(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    feedback = {"role": "user", "content": f"Correct the JSON to pass validation.\n{exception}"}
    if kwargs.get("conversation"):
        # The server has already appended the previous input and output.
        return {**kwargs, "messages": [feedback]}
    replay = [
        item.model_dump(mode="json", by_alias=True, exclude_unset=True)
        for item in getattr(response, "output", None) or ()
    ]
    return with_messages(kwargs, *replay, feedback)


class _ResponsesSchema(OpenAIHandlerBase):
    """Extract a record from text.format without adding a synthetic function tool."""

    mode = Mode.RESPONSES_TOOLS
    _text_only = supports_schema_strict = True

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        request = _responses_options(kwargs)
        if response_model is None:
            return None, request
        if request.get("background") and not request.get("stream"):
            raise ValueError("Use a raw Responses request for a background job, then retrieve its result")
        model = _ensure_schema(response_model)
        self._register_streaming_from_kwargs(model, kwargs)
        if (parameters := self._schema(model, request)) is not None:
            _ensure_text_format_config(request, model, parameters)
        return model, request

    def _schema(self, model: Model, request: Payload) -> Payload | None:
        return wire_schema(model, strict_json_schema) if request.get("strict", True) else wire_schema(model)

    handle_reask = staticmethod(_reask_response_text)

    def _parse_completion(self, response: Any, model: Model, context: Context, strict: bool | None) -> Any:
        args = response_json(response, None if self._text_only else model.__name__)
        if not args:
            if self._text_only:
                raise malformed(response, self.mode.value, "No structured text in the Responses answer")
            args = self._extract_tool_call_json(response)
        return model.model_validate_json(args, context=context, strict=strict)


class OpenAIResponsesToolsHandler(_ResponsesSchema):
    _text_only = supports_schema_strict = False
    handle_reask = staticmethod(reask_responses_tools)

    def _schema(self, model: Model, request: Payload) -> Payload | None:
        function_only = _protocol(request.get("model")) == "responses_function"
        if function_only:
            request.pop("strict", None)
            tool: Payload = dict(function_tool(model)["function"], type="function", name=model.__name__, strict=False)
        else:
            tool = wire_schema(model, responses_tool)
        caller_tools = request.get("tools") or []
        request["tools"] = [*caller_tools, tool]
        if not caller_tools:
            request.setdefault("tool_choice", {"type": "function", "name": tool["name"]})
        return None if function_only else tool["parameters"]


_NATIVE_TEXT = ModeHandlers._bind(_ResponsesSchema())
_NATIVE_FUNCTION = ModeHandlers._bind(OpenAIResponsesToolsHandler())


def _native_handler(model: str | None) -> ModeHandlers:
    return _NATIVE_FUNCTION if _protocol(model) == "responses_function" else _NATIVE_TEXT


_HANDLERS, _names = _publish(
    OpenAIToolsHandler,
    OpenAIJSONSchemaHandler,
    OpenAIMDJSONHandler,
    OpenAIParallelToolsHandler,
    OpenAIResponsesToolsHandler,
    OpenAIJSONHandler,
)
__all__ = [
    "handle_openrouter_structured_outputs",
    "reask_default",
    "reask_md_json",
    "reask_responses_tools",
    "reask_tools",
    *_names,
]
