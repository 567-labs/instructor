"""v2 xAI client factory.

Creates Instructor instances for xAI's Grok models using the v2 registry system.

The xAI SDK has a unique API that differs from OpenAI. This client handles
the translation between Instructor's interface and xAI's native SDK.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, cast, overload

from pydantic import BaseModel

from instructor.v2.core.client import AsyncInstructor, Instructor
from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from instructor.v2.dsl.iterable import IterableBase
from instructor.v2.dsl.parallel import get_types_array
from instructor.v2.dsl.partial import PartialBase
from instructor.v2.dsl.simple_type import AdapterBase
from instructor.v2.core.response_model import prepare_response_model

# Ensure handlers are registered (decorators auto-register on import)
from instructor.v2.providers.xai import handlers

if TYPE_CHECKING:
    from xai_sdk.sync.client import Client as SyncClient
    from xai_sdk.aio.client import Client as AsyncClient
    from xai_sdk import chat as xchat
else:
    try:
        from xai_sdk.sync.client import Client as SyncClient
        from xai_sdk.aio.client import Client as AsyncClient
        from xai_sdk import chat as xchat
    except ImportError:
        SyncClient = None
        AsyncClient = None
        xchat = None


def _get_model_schema(response_model: Any) -> dict[str, Any]:
    """Get JSON schema from a response model."""
    if hasattr(response_model, "model_json_schema") and callable(
        response_model.model_json_schema
    ):
        return response_model.model_json_schema()
    return {}


def _get_model_name(response_model: Any) -> str:
    """Get the name of a response model."""
    return getattr(response_model, "__name__", "Model")


def _finalize_parsed_response(parsed: Any, raw_response: Any) -> Any:
    """Finalize parsed response, attaching raw response."""
    if isinstance(parsed, BaseModel):
        parsed._raw_response = raw_response  # type: ignore[attr-defined]
    if isinstance(parsed, IterableBase):
        return [task for task in parsed.tasks]
    if isinstance(parsed, AdapterBase):
        return parsed.content
    return parsed


def _convert_messages(messages: list[dict[str, Any]]) -> list[Any]:
    return handlers._convert_messages_with_chat(messages, xchat)


def _add_md_json_instructions(
    messages: list[dict[str, Any]], response_model: Any
) -> list[dict[str, Any]]:
    """Ensure MD_JSON requests include a schema instruction for xAI."""
    schema = _get_model_schema(response_model)
    if not schema:
        return list(messages)

    instruction = (
        "Return your answer as JSON that matches this schema. "
        "Respond with JSON only (preferably inside a ```json code block). "
        f"Schema: {json.dumps(schema, indent=2)}"
    )

    new_messages = list(messages)
    if new_messages and new_messages[0].get("role") == "system":
        content = new_messages[0].get("content", "")
        new_messages[0] = {
            **new_messages[0],
            "content": f"{content}\n\n{instruction}" if content else instruction,
        }
        return new_messages

    return [{"role": "system", "content": instruction}, *new_messages]


def _iter_tool_call_arg_deltas(stream_iter: Any) -> Any:
    tools = handlers._ToolArguments()
    for response, _ in stream_iter:
        yield from tools.feed(response, native=True)


async def _aiter_tool_call_arg_deltas(stream_iter: Any) -> Any:
    tools = handlers._ToolArguments()
    async for response, _ in stream_iter:
        for delta in tools.feed(response, native=True):
            yield delta


def _parse_sample(response: Any, model: Any, mode: Mode, strict: bool) -> Any:
    from instructor.v2.core.function_calls import _validate_model_from_json
    from instructor.v2.core.json import extract_json_from_codeblock

    if mode == Mode.TOOLS and response.tool_calls:
        payload = response.tool_calls[0].function.arguments
    else:
        text = handlers._response_text(response)
        if not text:
            if mode == Mode.TOOLS:
                raise ValueError(
                    f"No tool calls returned from xAI and no text content available. Response: {response}"
                )
            raise ValueError(f"Could not extract JSON from xAI response: {response}")
        payload = extract_json_from_codeblock(text)
    parsed = _validate_model_from_json(model, payload, None, strict)
    return _finalize_parsed_response(parsed, response)


def _stream_models(
    chat: Any, mode: Mode, prepared: Any, original: Any, *, use_async: bool
) -> Any:
    events = chat.stream()
    if mode == Mode.TOOLS:
        chunks = (
            _aiter_tool_call_arg_deltas(events)
            if use_async
            else _iter_tool_call_arg_deltas(events)
        )
    elif use_async:
        chunks = (chunk.content async for _, chunk in events)
    else:
        chunks = (chunk.content for _, chunk in events)
    if issubclass(prepared, IterableBase):
        parser = (
            prepared.tasks_from_chunks_async
            if use_async
            else prepared.tasks_from_chunks
        )
    elif issubclass(prepared, PartialBase):
        parser = (
            prepared.model_from_chunks_async
            if use_async
            else prepared.model_from_chunks
        )
    else:
        raise ValueError(
            f"Unsupported response model type for streaming: {_get_model_name(original)}"
        )
    return parser(chunks)


@overload
def from_xai(
    client: SyncClient,
    mode: Mode = Mode.TOOLS,
    **kwargs: Any,
) -> Instructor: ...


@overload
def from_xai(
    client: AsyncClient,
    mode: Mode = Mode.TOOLS,
    **kwargs: Any,
) -> AsyncInstructor: ...


def from_xai(
    client: SyncClient | AsyncClient,
    mode: Mode = Mode.TOOLS,
    **kwargs: Any,
) -> Instructor | AsyncInstructor:
    """Create an Instructor instance from an xAI client using v2 registry.

    Args:
        client: An instance of xAI client (sync or async)
        mode: The mode to use (defaults to Mode.TOOLS)
        **kwargs: Additional keyword arguments to pass to the Instructor constructor

    Returns:
        An Instructor instance (sync or async depending on the client type)

    Raises:
        ModeError: If mode is not registered for xAI
        ClientError: If client is not a valid xAI client instance

    Examples:
        >>> from xai_sdk.sync.client import Client
        >>> from instructor import Mode
        >>> from instructor.v2.providers.xai import from_xai
        >>>
        >>> client = Client()
        >>> instructor_client = from_xai(client, mode=Mode.TOOLS)
        >>>
        >>> # Or use JSON_SCHEMA mode
        >>> instructor_client = from_xai(client, mode=Mode.JSON_SCHEMA)
    """
    from instructor.v2.core.registry import mode_registry, require_mode

    mode = require_mode(Provider.XAI, mode)

    # Validate client type
    if SyncClient is None or AsyncClient is None:
        from instructor.v2.core.errors import ClientError

        raise ClientError(
            "The xai-sdk package is required to use the xAI provider. "
            'Install it with `uv pip install "instructor[xai]"` '
            '(or `pip install "instructor[xai]"`).'
        )

    if not isinstance(client, (SyncClient, AsyncClient)):
        from instructor.v2.core.errors import ClientError

        raise ClientError(
            f"Client must be an instance of xai_sdk.sync.client.Client or "
            f"xai_sdk.aio.client.Client. Got: {type(client).__name__}"
        )

    # Validate that handlers are registered for this mode
    mode_registry.get_handlers(Provider.XAI, mode)

    def prepare(
        response_model: type[BaseModel] | None,
        messages: list[dict[str, Any]],
        call_kwargs: dict[str, Any],
    ) -> tuple[Any, Any, dict[str, Any]]:
        model = call_kwargs.pop("model")
        # Remove instructor-specific kwargs that xAI doesn't support
        max_retries = call_kwargs.pop("max_retries", 3)
        validation_context = call_kwargs.pop(
            "validation_context", call_kwargs.pop("context", None)
        )
        call_kwargs.pop("hooks", None)
        if call_kwargs.pop("token_budget", None) is not None:
            raise ValueError("token_budget is not supported for xAI requests")
        is_stream = call_kwargs.pop("stream", False)

        prepared_model = response_model
        if response_model is not None and (
            mode in {Mode.TOOLS, Mode.PARALLEL_TOOLS, Mode.MD_JSON} or is_stream
        ):
            prepared_model = prepare_response_model(response_model)
            if mode == Mode.MD_JSON:
                messages = _add_md_json_instructions(messages, prepared_model)

        x_messages = _convert_messages(messages)
        chat = cast(
            Any, client.chat.create(model=model, messages=x_messages, **call_kwargs)
        )

        if response_model is None:
            return chat, None, {}
        if mode == Mode.JSON_SCHEMA and is_stream:
            chat.proto.response_format.CopyFrom(
                xchat.chat_pb2.ResponseFormat(
                    format_type="FORMAT_TYPE_JSON_SCHEMA",
                    schema=json.dumps(_get_model_schema(prepared_model)),
                )
            )
        elif mode == Mode.TOOLS:
            tool = xchat.tool(
                name=_get_model_name(prepared_model),
                description=prepared_model.__doc__ or "",
                parameters=_get_model_schema(prepared_model),
            )
            chat.proto.tools.append(tool)
            chat.proto.tool_choice.CopyFrom(xchat.required_tool(tool.function.name))
        elif mode == Mode.PARALLEL_TOOLS:
            for item in get_types_array(response_model):
                schema = _get_model_schema(item)
                chat.proto.tools.append(
                    xchat.tool(
                        name=schema["title"],
                        description=item.__doc__ or "",
                        parameters=schema,
                    )
                )

            def sample_parallel(**retry_kwargs: Any) -> Any:
                request = dict(call_kwargs)
                request.update(
                    model=model,
                    messages=_convert_messages(retry_kwargs["messages"]),
                    tools=list(chat.proto.tools),
                )
                # Async clients return a coroutine awaited by retry_async_v2.
                return client.chat.create(**request).sample()

            return (
                chat,
                prepared_model,
                {
                    "func": sample_parallel,
                    "provider": Provider.XAI,
                    "mode": mode,
                    "context": validation_context,
                    "max_retries": max_retries,
                    "args": (),
                    "kwargs": {"messages": list(messages)},
                },
            )
        return chat, prepared_model, {}

    async def acreate(
        response_model: type[BaseModel] | None,
        messages: list[dict[str, Any]],
        strict: bool = True,
        **call_kwargs: Any,
    ) -> Any:
        stream = call_kwargs.get("stream", False)
        chat, prepared, retry_options = prepare(response_model, messages, call_kwargs)
        if response_model is None:
            return await chat.sample()
        if stream and mode in {Mode.TOOLS, Mode.JSON_SCHEMA}:
            return _stream_models(chat, mode, prepared, response_model, use_async=True)
        if mode == Mode.JSON_SCHEMA:
            raw, parsed = await chat.parse(response_model)
            parsed._raw_response = raw
            return parsed
        if mode == Mode.PARALLEL_TOOLS:
            from instructor.v2.core.retry import retry_async_v2

            return await retry_async_v2(
                response_model=response_model, strict=strict, **retry_options
            )
        return _parse_sample(await chat.sample(), prepared, mode, strict)

    def create(
        response_model: type[BaseModel] | None,
        messages: list[dict[str, Any]],
        strict: bool = True,
        **call_kwargs: Any,
    ) -> Any:
        stream = call_kwargs.get("stream", False)
        chat, prepared, retry_options = prepare(response_model, messages, call_kwargs)
        if response_model is None:
            return chat.sample()
        if stream and mode in {Mode.TOOLS, Mode.JSON_SCHEMA}:
            return _stream_models(chat, mode, prepared, response_model, use_async=False)
        if mode == Mode.JSON_SCHEMA:
            raw, parsed = chat.parse(response_model)
            parsed._raw_response = raw
            return parsed
        if mode == Mode.PARALLEL_TOOLS:
            from instructor.v2.core.retry import retry_sync_v2

            return retry_sync_v2(
                response_model=response_model, strict=strict, **retry_options
            )
        return _parse_sample(chat.sample(), prepared, mode, strict)

    # Return sync or async instructor
    if isinstance(client, AsyncClient):
        return AsyncInstructor(
            client=client,
            create=acreate,
            provider=Provider.XAI,
            mode=mode,
            **kwargs,
        )
    return Instructor(
        client=client,
        create=create,
        provider=Provider.XAI,
        mode=mode,
        **kwargs,
    )
