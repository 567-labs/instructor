"""Bind native xAI chat clients and translate cumulative events."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, overload

import instructor as api
from instructor import _optional as optional
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.providers._clients import check_type, client_exports, require_sdk

if TYPE_CHECKING:
    from instructor.v2.core.hooks import Hooks
    from instructor.v2.core.protocols import Context, Model, Payload
    from instructor.v2.core.registry import ModeHandlers


_SDK = {"SyncClient": "xai_sdk.sync.client:Client", "AsyncClient": "xai_sdk.aio.client:Client", "xchat": "xai_sdk:chat"}


def _sdk() -> tuple[Any, ...]:
    namespace = globals()
    sdk = tuple(namespace[name] if name in namespace else optional.sdk_attribute(path) for name, path in _SDK.items())
    return sdk if all(sdk) else (None, None, None)


__getattr__ = client_exports(
    globals(), SyncClient=lambda: _sdk()[0], AsyncClient=lambda: _sdk()[1], xchat=lambda: _sdk()[2]
)


def _get_model_schema(response_model: Any) -> Payload:
    from instructor.v2.core.wire_schema import wire_schema

    return wire_schema(response_model) if callable(getattr(response_model, "model_json_schema", None)) else {}


def _add_md_json_instructions(messages: list[Payload], response_model: Any) -> list[Payload]:
    from instructor.v2.core.messages import with_instruction
    from instructor.v2.providers.xai.handlers import XAIMDJSONHandler

    if not _get_model_schema(response_model):
        return list(messages)
    return with_instruction(messages, XAIMDJSONHandler._instruction(response_model))


def _get_model_name(response_model: Any) -> str:
    return getattr(response_model, "__name__", "Model")


def _finalize_parsed_response(parsed: Any, raw_response: Any) -> Any:
    from instructor.v2.core.handler import ModeHandler

    return ModeHandler._finalize_parsed_result(type(parsed), raw_response, parsed)


def _convert_messages(messages: list[Payload]) -> list[Any]:
    from instructor.v2.providers.xai.handlers import _convert_messages_with_chat

    return _convert_messages_with_chat(messages, __getattr__("xchat"))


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
    from instructor.v2.core.patch import _create_wrapper
    from instructor.v2.core.registry import require_mode
    from instructor.v2.providers.xai import handlers

    mode = require_mode(Provider.XAI, mode)
    SyncClient, AsyncClient, xchat = _sdk()
    SyncClient = require_sdk(SyncClient, Provider.XAI)
    check_type(client, (SyncClient, AsyncClient), "xai_sdk.sync.client.Client or xai_sdk.aio.client.Client")

    def sample(messages: list[Payload], stream: bool = False, **options: Any) -> Any:
        if specs := options.pop("_xai_tools", None):
            options["tools"] = [xchat.tool(**spec["function"]) for spec in specs]
        tool = options.pop("_xai_tool", None)
        schema = options.pop("_xai_json_schema", None)
        shape = options.pop("_xai_shape", None)
        chat = client.chat.create(messages=handlers._convert_messages_with_chat(messages, xchat), **options)
        if shape is not None:
            return chat.parse(shape)
        if tool:
            chat.proto.tools.append(xchat.tool(**tool))
            if not chat.proto.HasField("tool_choice"):
                chat.proto.tool_choice.CopyFrom(xchat.required_tool(tool["name"]))
        if schema:
            fmt = xchat.chat_pb2.ResponseFormat(
                format_type="FORMAT_TYPE_JSON_SCHEMA", schema=json.dumps(schema["schema"])
            )
            chat.proto.response_format.CopyFrom(fmt)
        return chat.stream() if stream else chat.sample()

    model = kwargs.get("model")
    single = None if mode is Mode.PARALLEL_TOOLS else _submit
    wrapper = api.AsyncInstructor if isinstance(client, AsyncClient) else api.Instructor
    return wrapper._from_sdk(
        _create_wrapper, client, sample, Provider.XAI, mode, kwargs, default_model=model, single_attempt=single
    )


def _submit(
    send: Callable[..., Any],
    prepared: Model | None,
    _provider: Provider,
    mode: Mode,
    context: Context,
    _retries: Any,
    _args: tuple[Any, ...],
    request: Payload,
    strict: bool,
    hooks: Hooks | None,
    token_budget: int | None,  # noqa: ARG001
    *,
    _handlers: ModeHandlers,
) -> Any:
    """Keep the native single-sample contract and direct validation errors."""
    from instructor.v2.core.protocols import parse
    from instructor.v2.core.streaming import supports_stream
    from instructor.v2.core.utils import _map_result, is_async

    stream = request.pop("stream", False)
    if prepared is None:
        return send(**request)
    if stream and not supports_stream(prepared):
        if mode is not Mode.MD_JSON:
            raise ValueError(f"Unsupported response model type for streaming: {_get_model_name(prepared)}")
        stream = False

    # SDK parse() cannot forward Pydantic context or override strictness.
    policy = request.pop("strict", None if mode is Mode.JSON_SCHEMA and not stream else strict)
    if policy is None and context is None:
        request["_xai_shape"] = vars(prepared).get("__wrapped__", prepared)

    def decode(response: Any) -> Any:
        if hooks and not stream:
            hooks.emit_completion_response(response[0] if isinstance(response, tuple) else response)
        return parse(_handlers.response_parser, response, prepared, context, policy, stream, is_async(send))

    return _map_result(send(stream=stream, **request), decode)
