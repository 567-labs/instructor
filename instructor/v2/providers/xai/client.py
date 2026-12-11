"""Bind native xAI chat clients and translate cumulative events."""

from __future__ import annotations

import json
from functools import partial
from typing import TYPE_CHECKING, Any, overload

import instructor as api
from instructor import _optional as optional
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.providers._clients import check_type, client_exports

if TYPE_CHECKING:
    from instructor.v2.core.protocols import Context, Model, Payload


_SDK = {"SyncClient": "xai_sdk.sync.client:Client", "AsyncClient": "xai_sdk.aio.client:Client", "xchat": "xai_sdk:chat"}


def _sdk():
    namespace = globals()
    sdk = tuple(namespace[name] if name in namespace else optional.sdk_attribute(path) for name, path in _SDK.items())
    return sdk if all(sdk) else (None, None, None)


__getattr__ = client_exports(
    globals(), SyncClient=lambda: _sdk()[0], AsyncClient=lambda: _sdk()[1], xchat=lambda: _sdk()[2]
)


def _get_model_schema(response_model: Any) -> Payload:
    from instructor.v2.core.wire_schema import wire_schema

    return wire_schema(response_model) if callable(getattr(response_model, "model_json_schema", None)) else {}


def _get_model_name(response_model: Any) -> str:
    """Get the name of a response model."""
    return getattr(response_model, "__name__", "Model")


def _finalize_parsed_response(parsed: Any, raw_response: Any) -> Any:
    from instructor.v2.core.handler import ModeHandler

    return ModeHandler._finalize_parsed_result(type(parsed), raw_response, parsed)


def _convert_messages(messages: list[Payload]) -> list[Any]:
    from instructor.v2.providers.xai.handlers import _convert_messages_with_chat

    return _convert_messages_with_chat(messages, __getattr__("xchat"))


def _add_md_json_instructions(messages: list[Payload], response_model: Any) -> list[Payload]:
    """Ensure MD_JSON requests include a schema instruction for xAI."""
    from instructor.v2.core.messages import with_instruction

    schema = _get_model_schema(response_model)
    if not schema:
        return list(messages)

    instruction = (
        "Return your answer as JSON that matches this schema. "
        "Respond with JSON only (preferably inside a ```json code block). "
        f"Schema: {json.dumps(schema, indent=2, ensure_ascii=False)}"
    )

    return with_instruction(messages, instruction)


def _iter_tool_call_arg_deltas(stream_iter: Any) -> Any:
    from instructor.v2.providers.xai.handlers import XAIToolsHandler

    return XAIToolsHandler().extract_streaming_json(stream_iter)


def _aiter_tool_call_arg_deltas(stream_iter: Any) -> Any:
    from instructor.v2.providers.xai.handlers import XAIToolsHandler

    return XAIToolsHandler().extract_streaming_json_async(stream_iter)


@overload
def from_xai(client: optional.xai.Client, mode: Mode = Mode.TOOLS, **kwargs: Any) -> api.Instructor: ...


@overload
def from_xai(client: optional.async_xai.Client, mode: Mode = Mode.TOOLS, **kwargs: Any) -> api.AsyncInstructor: ...


def from_xai(
    client: optional.xai.Client | optional.async_xai.Client, mode: Mode = Mode.TOOLS, **kwargs: Any
) -> api.Instructor | api.AsyncInstructor:
    """Wrap the native xAI chat API for tools, JSON schema, and Markdown."""
    from instructor.v2.core.errors import ClientError
    from instructor.v2.core.patch import _bind_create, patch_v2
    from instructor.v2.core.registry import require_mode
    from instructor.v2.providers.xai import handlers

    mode = require_mode(Provider.XAI, mode)
    SyncClient, AsyncClient, xchat = _sdk()
    if SyncClient is None:
        raise ClientError('The xai-sdk package is required. Install it with `uv pip install "instructor[xai]"`.')
    check_type(client, (SyncClient, AsyncClient), "xai_sdk.sync.client.Client or xai_sdk.aio.client.Client")
    asynchronous = isinstance(client, AsyncClient)
    chat_api: Any = client.chat

    wrapper = api.AsyncInstructor if asynchronous else api.Instructor
    if mode is Mode.PARALLEL_TOOLS:

        def sample(messages: list[Payload], _xai_tools: list[Payload] | None = None, **options: Any) -> Any:
            if _xai_tools:
                options["tools"] = [xchat.tool(**spec["function"]) for spec in _xai_tools]
            return chat_api.create(messages=handlers._convert_messages_with_chat(messages, xchat), **options).sample()

        return wrapper._from_sdk(patch_v2, client, sample, Provider.XAI, mode, kwargs)

    submit = partial(_submit, chat_api, xchat, handlers._HANDLERS[mode]())

    return wrapper(client=client, create=_bind_create(submit, asynchronous), provider=Provider.XAI, mode=mode, **kwargs)


def _submit(
    chat_api: Any,
    xchat: Any,
    handler: Any,
    /,
    response_model: Model | None,
    messages: list[Payload],
    strict: bool | None = None,
    context: Context = None,
    validation_context: Context = None,
    **options: Any,
) -> Any:
    from instructor.v2.core.exceptions import RegistryValidationMixin
    from instructor.v2.core.response_model import prepare_response_model
    from instructor.v2.core.streaming import supports_stream
    from instructor.v2.core.utils import _map_result, is_model
    from instructor.v2.providers.xai import handlers

    mode = handler.mode
    # A native stream is already iterable. Only samples and parsed replies need decoding.
    stream = options.pop("stream", False)
    options.pop("max_retries", None)
    options.pop("_raw_completion", None)
    hooks = options.pop("hooks", None)
    if options.pop("validation_feedback", "full") != "full":
        raise ValueError("Native xAI validation feedback requires PARALLEL_TOOLS mode")
    if options.pop("token_budget", None) is not None:
        raise ValueError("token_budget is not supported for xAI requests")

    prepared = prepare_response_model(response_model)
    context = RegistryValidationMixin.validate_context_parameters(
        context, validation_context if prepared is not None else None
    )
    if mode is Mode.MD_JSON and prepared is not None:
        messages = _add_md_json_instructions(messages, prepared)
    chat = chat_api.create(messages=handlers._convert_messages_with_chat(messages, xchat), **options)
    if prepared is None:
        return chat.sample()

    def decode(response: Any) -> Any:
        if hooks:
            hooks.emit_completion_response(response[0] if isinstance(response, tuple) else response)
        policy = strict if mode is Mode.JSON_SCHEMA else strict is not False
        return handler.parse_response(response, prepared, context, policy, stream=False)

    if mode is Mode.JSON_SCHEMA and not stream and strict is None and context is None:
        # The SDK's parse() does not accept validation options. Use its native
        # path only when none were supplied, and give aliases a concrete schema.
        shape = response_model if is_model(response_model) else prepared
        return _map_result(chat.parse(shape), decode)
    _configure(chat, xchat, mode, prepared)
    if stream and supports_stream(prepared):
        return handler._parse_streaming_response(
            prepared, chat.stream(), context, strict is not False, lazy_partial=True, tool_name=prepared.__name__
        )
    if stream and mode is not Mode.MD_JSON:
        raise ValueError(f"Unsupported response model type for streaming: {_get_model_name(response_model)}")
    return _map_result(chat.sample(), decode)


def _configure(chat: Any, xchat: Any, mode: Mode, prepared: Model) -> None:
    from instructor.v2.core.wire_schema import wire_schema
    from instructor.v2.providers.xai.handlers import _tool

    if mode is Mode.TOOLS:
        tool = xchat.tool(**_tool(prepared))
        chat.proto.tools.append(tool)
        if not chat.proto.HasField("tool_choice"):
            chat.proto.tool_choice.CopyFrom(xchat.required_tool(tool.function.name))
    elif mode is Mode.JSON_SCHEMA:
        fmt = xchat.chat_pb2.ResponseFormat(
            format_type="FORMAT_TYPE_JSON_SCHEMA", schema=json.dumps(wire_schema(prepared))
        )
        chat.proto.response_format.CopyFrom(fmt)
