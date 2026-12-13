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
    from instructor.v2.core.protocols import Context, Model, Payload, Validation
    from instructor.v2.core.registry import ModeHandlers


_SDK = {"SyncClient": "xai_sdk.sync.client:Client", "AsyncClient": "xai_sdk.aio.client:Client", "xchat": "xai_sdk:chat"}

__getattr__ = client_exports(globals(), **_SDK)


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
    SyncClient, AsyncClient, xchat = (require_sdk(__getattr__(name), Provider.XAI) for name in _SDK)
    check_type(client, (SyncClient, AsyncClient), "xai_sdk.sync.client.Client or xai_sdk.aio.client.Client")

    def sample(messages: list[Payload], stream: bool = False, **options: Any) -> Any:
        shape = _configure_chat(xchat, options)
        chat = client.chat.create(messages=handlers._convert_messages(messages, xchat), **options)
        if shape is not None:
            return chat.parse(shape)
        return chat.stream() if stream else chat.sample()

    model = kwargs.get("model")
    single = None if mode is Mode.PARALLEL_TOOLS else _submit
    wrapper = api.AsyncInstructor if isinstance(client, AsyncClient) else api.Instructor
    return wrapper._from_sdk(
        _create_wrapper, client, sample, Provider.XAI, mode, kwargs, default_model=model, single_attempt=single
    )


def _configure_chat(sdk: Any, options: Payload) -> Model | None:
    if specs := options.pop("_xai_tools", None):
        options["tools"] = [sdk.tool(**spec["function"]) for spec in specs]
    if tool := options.pop("_xai_tool", None):
        options["tools"] = [*(options.get("tools") or ()), sdk.tool(**tool)]
        if options.get("tool_choice") is None:
            options["tool_choice"] = sdk.required_tool(tool["name"])
    shape = options.pop("_xai_shape", None)
    match shape, options.pop("_xai_json_schema", None):
        case None, {"schema": schema}:
            options["response_format"] = sdk.chat_pb2.ResponseFormat(
                format_type="FORMAT_TYPE_JSON_SCHEMA", schema=json.dumps(schema)
            )
    return shape


def _sample_options(
    model: Model, mode: Mode, request: Payload, context: Context, strict: bool | None, hooks: Hooks | None
) -> tuple[bool, Validation]:
    from instructor.v2.core.protocols import Validation
    from instructor.v2.core.streaming import supports_stream

    stream = bool(request.pop("stream", False))
    match mode, stream:
        case Mode.JSON_SCHEMA, False:
            strict = None
        case Mode.MD_JSON, True:
            stream = supports_stream(model)
        case _, True if not supports_stream(model):
            raise ValueError(f"Unsupported response model type for streaming: {model.__name__}")
    # SDK parse() cannot forward Pydantic context or override strictness.
    policy = request.pop("strict", strict)
    if policy is None and context is None:
        request["_xai_shape"] = vars(model).get("__wrapped__", model)
    if hooks:
        hooks.emit_completion_arguments(stream=stream, **request)
    # Native chat appends the result declaration to any caller-supplied tools.
    name = request.get("_xai_tool", {}).get("name")
    return stream, Validation(context, policy, name, mode is Mode.TOOLS and bool(request.get("tools")))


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
    from instructor.v2.core.registry import bound_decoder
    from instructor.v2.core.utils import _map_result, is_async
    from instructor.v2.providers.xai.handlers import _raw

    if prepared is None:
        request.pop("stream", None)
        return send(**request)
    stream, validate = _sample_options(prepared, mode, request, context, strict, hooks)
    decoder = bound_decoder(_handlers.response_parser)

    def decode(response: Any) -> Any:
        if hooks and not stream:
            hooks.emit_completion_response(_raw(response))
        if decoder is not None:
            return decoder._decode(response, prepared, validate, stream, direct=True)
        return parse(_handlers.response_parser, response, prepared, context, validate.strict, stream, is_async(send))

    return _map_result(send(stream=stream, **request), decode)
