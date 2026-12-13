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
from instructor._types import AsyncRetry, Context, Payload, SyncRetry, TypeForm, _BudgetOptions
from instructor.v2.core.exceptions import RegistryValidationMixin
from instructor.v2.core.hooks import Hooks
from instructor.v2.core.mode import RESPONSES_MODES
from instructor.v2.core.openai_endpoints import chat_defaults
from instructor.v2.core.providers import Mode, Provider

if TYPE_CHECKING:
    from instructor.v2.core.protocols import Model
    from instructor.v2.core.registry import ModeHandlers

    _Resolver = Callable[[str | None], ModeHandlers]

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
        **kwargs: Unpack[_BudgetOptions],
    ) -> T_Model: ...


class AsyncInstructorChatCompletionCreate(Protocol):
    async def __call__(
        self,
        response_model: TypeForm[T_Model] | None = None,
        context: Context = None,
        max_retries: AsyncRetry = 1,
        *args: Any,
        **kwargs: Unpack[_BudgetOptions],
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

    if client is None:
        if create is None:
            raise ValueError("Either client or create must be provided")
        return patch_v2(create, provider, mode)
    endpoint = client.chat.completions
    cast(Any, endpoint).create = patch_v2(create if create is not None else endpoint.create, provider, mode)
    return client


@deprecated("apatch is deprecated, use patch instead")
def apatch(
    client: sdk.openai.AsyncOpenAI, mode: Mode = Mode.TOOLS, provider: Provider = Provider.OPENAI
) -> sdk.openai.AsyncOpenAI:
    """Deprecated alias for :func:`patch`."""
    return patch(client, mode=mode, provider=provider)


class _RequestPolicy:
    def __init__(self, provider: Provider, mode: Mode, default: str | None, resolve: _Resolver | None, single: bool):
        from instructor.v2.core.budget import _validate_token_budget
        from instructor.v2.core.registry import mode_registry

        self.validate_budget = _validate_token_budget
        self.default_model = default
        self.provider = provider
        self.single = single
        self.resolve = resolve or (lambda _: mode_registry.get_handlers(provider, mode))
        self.chat = provider is Provider.OPENAI and mode not in RESPONSES_MODES
        self.parallel = mode in Mode.parallel_modes()

    def options(self, kwargs: Payload, model: object, context: Context, namespace: str, feedback: str) -> Context:
        legacy = kwargs.pop("validation_context", None)
        if legacy is not None and (model is not None or not self.single):
            context = RegistryValidationMixin.validate_context_parameters(context, legacy)
        if feedback not in ("full", "compact"):
            raise ValueError("validation_feedback must be 'full' or 'compact'")
        if not isinstance(namespace, str) or not namespace:
            raise ValueError("cache_namespace must be a non-empty string")
        return context

    def prepare(
        self, model: TypeForm[Any] | None, kwargs: Payload, strict: object, compact: bool, budget: int | None
    ) -> tuple[ModeHandlers, Model | None, Payload]:
        if self.single and compact:
            raise ValueError("Native xAI validation feedback requires PARALLEL_TOOLS mode")
        self.validate_budget(budget, response_model=model, kwargs=kwargs, provider=self.provider)
        if self.default_model is not None:
            kwargs.setdefault("model", self.default_model)
        handlers = self.resolve(kwargs.get("model"))
        if isinstance(strict, bool) and model is not None and handlers.supports_schema_strict:
            kwargs["strict"] = strict
        prepared, kwargs = handlers.prepare(model, kwargs, self.parallel)
        if self.chat:
            chat_defaults(kwargs, structured=prepared is not None)
        return handlers, prepared, kwargs


def _create_wrapper(
    func: Callable[..., Any],
    provider: Provider,
    mode: Mode,
    default_model: str | None,
    resolve: _Resolver | None = None,
    *,
    single_attempt: Callable[..., Any] | None = None,
) -> Callable[..., Any]:
    from pydantic_core import PydanticUndefined, PydanticUndefinedType

    from instructor.v2.core.retry import retry_async_v2, retry_sync_v2
    from instructor.v2.core.templating import handle_templating
    from instructor.v2.core.utils import is_async
    from instructor.v2.providers._clients import as_async

    policy = _RequestPolicy(provider, mode, default_model, resolve, single_attempt is not None)
    cache_scope = uuid4().hex

    def create(
        response_model: TypeForm[Any] | None = None,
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
        context = policy.options(kwargs, response_model, context, cache_namespace, validation_feedback)
        compact = validation_feedback == "compact"
        handlers, model, kwargs = policy.prepare(response_model, kwargs, strict, compact, token_budget)
        kwargs = handle_templating(kwargs, mode=mode, provider=provider, context=context)
        if compact:
            from instructor.v2.core.feedback import compact_reasks

            handlers = compact_reasks(handlers, model)
        call = (model, provider, mode, context, max_retries, args, kwargs, strict is not False)
        if cache is None:
            return execute(*call, hooks, token_budget, _handlers=handlers)

        from instructor.v2.core.cache_response import _cached_call

        send = partial(execute, *call, token_budget=token_budget, _handlers=handlers)
        return _cached_call(call, send, func, response_model, hooks, _raw_completion, cache, cache_namespace, cache_ttl)

    retry, wrapped = (retry_async_v2, as_async(create)) if is_async(func) else (retry_sync_v2, create)
    execute = partial(single_attempt or retry, func)
    cast(Any, wrapped)._instructor_patched_create = True
    return wraps(func)(wrapped)
