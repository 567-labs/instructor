"""Bind native xAI chat clients and translate cumulative events."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, overload

from typing_extensions import Unpack

import instructor as api
from instructor import _optional as optional
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.providers._clients import Options, check_type, client_exports, require_sdk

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


@overload
def from_xai(client: optional.xai.Client, mode: Mode = ..., **kw: Unpack[Options]) -> api.Instructor: ...


@overload
def from_xai(client: optional.async_xai.Client, mode: Mode = ..., **kw: Unpack[Options]) -> api.AsyncInstructor: ...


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
        _set_output(chat, xchat, tool, schema)
        return chat.stream() if stream else chat.sample()

    model = kwargs.get("model")
    single = None if mode is Mode.PARALLEL_TOOLS else _submit
    wrapper = api.AsyncInstructor if isinstance(client, AsyncClient) else api.Instructor
    return wrapper._from_sdk(
        _create_wrapper, client, sample, Provider.XAI, mode, kwargs, default_model=model, single_attempt=single
    )


def _set_output(chat: Any, sdk: Any, tool: Payload | None, schema: Payload | None) -> None:
    if tool:
        chat.proto.tools.append(sdk.tool(**tool))
        if not chat.proto.HasField("tool_choice"):
            chat.proto.tool_choice.CopyFrom(sdk.required_tool(tool["name"]))
    if schema:
        fmt = sdk.chat_pb2.ResponseFormat(format_type="FORMAT_TYPE_JSON_SCHEMA", schema=json.dumps(schema["schema"]))
        chat.proto.response_format.CopyFrom(fmt)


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

    requested = request.pop("stream", False)
    if prepared is None:
        return send(**request)
    stream = requested and supports_stream(prepared)
    if requested and not stream and mode is not Mode.MD_JSON:
        raise ValueError(f"Unsupported response model type for streaming: {prepared.__name__}")

    # SDK parse() cannot forward Pydantic context or override strictness.
    policy = request.pop("strict", None if mode is Mode.JSON_SCHEMA and not stream else strict)
    if policy is None and context is None:
        request["_xai_shape"] = vars(prepared).get("__wrapped__", prepared)

    def decode(response: Any) -> Any:
        if hooks and not stream:
            hooks.emit_completion_response(response[0] if isinstance(response, tuple) else response)
        return parse(_handlers.response_parser, response, prepared, context, policy, stream, is_async(send))

    return _map_result(send(stream=stream, **request), decode)
