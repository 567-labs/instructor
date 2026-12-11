"""Wrap sync and async SDK calls with the same validation and caching policy."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Awaitable, Callable
from functools import partial, wraps
from typing import TYPE_CHECKING, Any, Protocol, Union, cast, overload
from uuid import uuid4

from typing_extensions import TypeVar, Unpack, deprecated

from instructor import _optional as sdk
from instructor._types import AsyncRetry, Context, RequestOptions, SyncRetry, TypeForm
from instructor.v2.core.exceptions import RegistryValidationMixin
from instructor.v2.core.hooks import Hooks
from instructor.v2.core.mode import RESPONSES_MODES
from instructor.v2.core.openai_endpoints import chat_defaults
from instructor.v2.core.providers import Mode, Provider

if TYPE_CHECKING:
    from instructor.v2.core.registry import ModeHandlers

_OpenAI = Union["sdk.openai.OpenAI", "sdk.openai.AsyncOpenAI"]
Client = TypeVar("Client", bound=_OpenAI)

logger = logging.getLogger("instructor.v2")


T_Model = TypeVar("T_Model", default=Any)
T_Retval = TypeVar("T_Retval")


class InstructorChatCompletionCreate(Protocol):
    def __call__(
        self,
        response_model: TypeForm[T_Model] | None = None,
        context: Context = None,
        max_retries: SyncRetry = 1,
        *args: Any,
        **kwargs: Unpack[RequestOptions],
    ) -> T_Model: ...


class AsyncInstructorChatCompletionCreate(Protocol):
    async def __call__(
        self,
        response_model: TypeForm[T_Model] | None = None,
        context: Context = None,
        max_retries: AsyncRetry = 1,
        *args: Any,
        **kwargs: Unpack[RequestOptions],
    ) -> T_Model: ...


@overload
def patch_v2(
    func: Callable[..., Awaitable[Any]], provider: Provider, mode: Mode, default_model: str | None = None
) -> AsyncInstructorChatCompletionCreate: ...


@overload
def patch_v2(
    func: Callable[..., Any], provider: Provider, mode: Mode, default_model: str | None = None
) -> InstructorChatCompletionCreate: ...


def patch_v2(
    func: Callable[..., Any], provider: Provider, mode: Mode, default_model: str | None = None
) -> Callable[..., Any]:
    """Patch a function to use v2 registry for structured outputs."""
    logger.debug("Patching %s with %s", provider, mode)
    RegistryValidationMixin.validate_mode_registration(provider, mode)
    return _create_wrapper(func, provider, mode, default_model)


@overload
def patch(
    client: Client,
    create: Callable[..., Any] | None = None,
    mode: Mode = Mode.TOOLS,
    provider: Provider = Provider.OPENAI,
) -> Client: ...


@overload
def patch(
    *, create: Callable[..., Awaitable[Any]], mode: Mode = Mode.TOOLS, provider: Provider = Provider.OPENAI
) -> AsyncInstructorChatCompletionCreate: ...


@overload
def patch(
    *, create: Callable[..., T_Retval], mode: Mode = Mode.TOOLS, provider: Provider = Provider.OPENAI
) -> InstructorChatCompletionCreate: ...


def patch(
    client: _OpenAI | None = None,
    create: Callable[..., Any] | None = None,
    mode: Mode = Mode.TOOLS,
    provider: Provider = Provider.OPENAI,
) -> _OpenAI | InstructorChatCompletionCreate | AsyncInstructorChatCompletionCreate:
    """Patch chat-completion create methods with v2 registry handlers."""

    logger.debug("Patching client.chat.completions.create with %s", mode)

    if create is not None:
        func = create
    elif client is not None:
        func = client.chat.completions.create
    else:
        raise ValueError("Either client or create must be provided")

    new_create = patch_v2(func=func, provider=provider, mode=mode)

    if client is not None:
        cast(Any, client.chat.completions).create = new_create
        return client
    return new_create


@deprecated("apatch is deprecated, use patch instead")
def apatch(
    client: sdk.openai.AsyncOpenAI, mode: Mode = Mode.TOOLS, provider: Provider = Provider.OPENAI
) -> sdk.openai.AsyncOpenAI:
    """Deprecated alias for :func:`patch`."""
    return patch(client, mode=mode, provider=provider)


def _options(
    kwargs: dict[str, Any], model: Any, budget: int | None, provider: Provider, namespace: str, feedback: str
) -> None:
    if feedback not in ("full", "compact"):
        raise ValueError("validation_feedback must be 'full' or 'compact'")
    if budget is not None:
        from instructor.v2.core.budget import _validate_token_budget

        if provider is Provider.XAI:
            raise ValueError("token_budget is not supported for xAI requests")
        _validate_token_budget(budget, response_model=model, kwargs=kwargs)
    if not isinstance(namespace, str) or not namespace:
        raise ValueError("cache_namespace must be a non-empty string")


def _create_wrapper(
    func: Callable[..., Any],
    provider: Provider,
    mode: Mode,
    default_model: str | None,
    resolve: Callable[[str | None], ModeHandlers] | None = None,
    *,
    single_attempt: Callable[..., Any] | None = None,
) -> Callable[..., Any]:
    from pydantic_core import PydanticUndefined, PydanticUndefinedType

    from instructor.v2.core.protocols import Model
    from instructor.v2.core.registry import mode_registry
    from instructor.v2.core.retry import retry_async_v2, retry_sync_v2
    from instructor.v2.core.templating import handle_templating
    from instructor.v2.core.utils import is_async

    chat = provider is Provider.OPENAI and mode not in RESPONSES_MODES
    cache_scope = uuid4().hex
    parallel = mode in Mode.parallel_modes()
    asynchronous = is_async(func)
    execute = partial(single_attempt or (retry_async_v2 if asynchronous else retry_sync_v2), func)

    def create(
        response_model: Model | None = None,
        context: Context = None,
        max_retries: Any = 1,
        strict: bool | PydanticUndefinedType = PydanticUndefined,
        hooks: Hooks | None = None,
        token_budget: int | None = None,
        *args: Any,
        validation_feedback: str = "full",
        cache: Any = None,
        cache_namespace: str = cache_scope,
        cache_ttl: int | None = None,
        _raw_completion: deque[Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        if "validation_context" in kwargs:
            legacy = kwargs.pop("validation_context")
            raw = single_attempt is not None and response_model is None
            context = RegistryValidationMixin.validate_context_parameters(context, None if raw else legacy)
        _options(kwargs, response_model, token_budget, provider, cache_namespace, validation_feedback)
        if default_model is not None:
            kwargs.setdefault("model", default_model)

        handlers = resolve(kwargs.get("model")) if resolve else mode_registry.get_handlers(provider, mode)
        if isinstance(strict, bool) and response_model is not None and handlers.supports_schema_strict:
            kwargs["strict"] = strict

        model, kwargs = handlers.prepare(response_model, kwargs, parallel)
        if chat:
            chat_defaults(kwargs, structured=model is not None)
        if context:
            kwargs = handle_templating(kwargs, mode=mode, provider=provider, context=context)

        if validation_feedback == "compact":
            if single_attempt:
                raise ValueError("Native xAI validation feedback requires PARALLEL_TOOLS mode")
            from instructor.v2.core.feedback import compact_reasks

            handlers = compact_reasks(handlers, model)
        call = (model, provider, mode, context, max_retries, args, kwargs, strict is not False)
        if cache is None:
            return execute(*call, hooks, token_budget, _handlers=handlers)

        from instructor.v2.core.cache_response import _cached_call

        send = partial(execute, *call, token_budget=token_budget, _handlers=handlers)
        return _cached_call(call, send, func, response_model, hooks, _raw_completion, cache, cache_namespace, cache_ttl)

    return wraps(func)(_bind_create(create, asynchronous))


def _bind_create(create: Callable[..., Any], asynchronous: bool) -> Callable[..., Any]:
    """Preserve omitted strictness and the SDK's sync or async calling convention."""
    from instructor.v2.providers._clients import as_async

    wrapped = as_async(create) if asynchronous else create
    cast(Any, wrapped)._instructor_patched_create = True
    return wrapped
