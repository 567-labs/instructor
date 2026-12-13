"""Shared retry policy, request accounting and completion validation."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Generator
from contextlib import suppress
from functools import cached_property
from time import monotonic
from types import TracebackType
from typing import Any, Generic, NoReturn, TypeGuard, TypeVar

from pydantic import BaseModel, ValidationError
from typing_extensions import Self

from instructor import _optional as sdk
from instructor import _public
from instructor.v2.core.budget import _budget_error, _validate_token_budget
from instructor.v2.core.errors import (
    AsyncValidationError,
    FailedAttempt,
    IncompleteOutputException,
    InstructorRetryException,
    ResponseParsingError,
    TokenBudgetError,
)
from instructor.v2.core.exceptions import RegistryValidationMixin
from instructor.v2.core.handler import _finish
from instructor.v2.core.hooks import HookName, Hooks
from instructor.v2.core.messages import extract_messages, isolate_retry_kwargs
from instructor.v2.core.protocols import AsyncRetry, Context, Payload, SyncRetry, Validation, parse
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.core.registry import ModeHandlers, bound_decoder, mode_registry
from instructor.v2.core.tools import _declaration, tool_selection
from instructor.v2.core.usage import _EMPTY_CHAT, _first_usage, has_compatible_usage, update_total_usage
from instructor.v2.core.usage import _usage_snapshot as _usage_snapshot
from instructor.v2.core.usage import _usage_total_tokens as _usage_total_tokens
from instructor.v2.core.utils import reject_async_validators
from instructor.v2.dsl._stream import owned
from instructor.v2.dsl.partial import PartialBase

logger = logging.getLogger("instructor.v2.retry")

T_Model = TypeVar("T_Model", bound=BaseModel)
_TERMINAL = (IncompleteOutputException, TokenBudgetError)
_RETRYABLE_PARSE_ERRORS = (ValidationError, json.JSONDecodeError, AsyncValidationError, ResponseParsingError)


def _finalize_parsed_response(parsed: Any, response: Any, total_usage: Any = None, *, owned: bool = False) -> Any:
    return _finish(parsed, response, total_usage if owned else _usage_snapshot(total_usage))


def _initialize_usage(provider: Provider | Mode) -> Any:
    if provider is Provider.ANTHROPIC or (isinstance(provider, Mode) and provider.name.startswith("ANTHROPIC_")):
        from instructor.v2.providers.anthropic.usage import initialize_usage

        return initialize_usage()

    # Other native SDKs do not produce Chat usage. Do not load OpenAI
    # just to initialize accounting for them or for local create functions.
    import sys

    if provider is Provider.GROQ and (native := sys.modules.get("groq.types.completion_usage")):
        return native.CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    if "openai" not in sys.modules:
        return None

    from openai.types.completion_usage import CompletionUsage

    return CompletionUsage.model_validate(_EMPTY_CHAT)


async def _schedule(indices: range) -> AsyncIterator[int]:
    """Check for cancellation between attempts even if the SDK never suspends."""
    for index in indices:
        yield index
        from asyncio import sleep

        await sleep(0)


Policy = TypeVar("Policy", "sdk.tenacity.Retrying", "sdk.tenacity.AsyncRetrying")


class _RetryState(Generic[Policy]):
    """Track failures, token usage and hooks for a single request."""

    manager: sdk.tenacity.AttemptManager | None = None
    failure: Exception | None = None
    attempt = 0
    usage_complete = True
    declaration: object = None

    def __init__(
        self,
        provider: Provider,
        mode: Mode,
        kwargs: Payload,
        retries: int | Policy,
        hooks: Hooks | None,
        budget: int | None,
        handlers: ModeHandlers | None,
    ) -> None:
        self.provider = provider
        self.standalone = handlers is None
        if handlers is None:
            kwargs = isolate_retry_kwargs(kwargs)
            RegistryValidationMixin.validate_mode_registration(provider, mode)
            handlers = mode_registry.get_handlers(provider, mode)
        self.kwargs = kwargs
        self.handlers = handlers
        self.decoder = bound_decoder(handlers.response_parser)
        self.hooks = hooks
        self.budget = budget
        self.policy: Policy | range = range(1, max(retries, 0) + 2) if isinstance(retries, int) else retries
        self.max_attempts = self.policy.stop - 1 if isinstance(self.policy, range) else None
        timeout = kwargs.get("timeout") if self.max_attempts else None
        self.deadline = monotonic() + timeout if isinstance(timeout, (int, float)) else None
        self.failed: list[FailedAttempt] = []

    @cached_property
    def usage(self) -> Any:
        return _initialize_usage(self.provider)

    def metadata(self, last: bool) -> Payload:
        return {"attempt_number": self.attempt, "max_attempts": self.max_attempts, "is_last_attempt": last}

    def begin(self, attempt: sdk.tenacity.AttemptManager | int) -> Self:
        if isinstance(attempt, int):
            self.attempt = attempt
        else:
            self.attempt = attempt.retry_state.attempt_number
            self.manager = attempt
            attempt.__enter__()
        self.received = False
        return self

    def _last(self) -> bool:
        return self.attempt == self.max_attempts or (self.deadline is not None and monotonic() >= self.deadline)

    def _listeners(self, event: HookName) -> Hooks | None:
        hooks = self.hooks
        return None if type(hooks) is Hooks and not hooks._handlers.get(event) else hooks

    def __enter__(self) -> None:
        if hooks := self._listeners(HookName.COMPLETION_KWARGS):
            self.declaration, _ = _declaration(self.kwargs, self.declaration)
            hooks.emit_completion_arguments(**self.kwargs)
        if self.decoder is not None:
            self.selection = tool_selection(self.kwargs, previous=self.declaration)

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, tb: TracebackType | None) -> bool:
        # Tenacity records and suppresses *every* exception. Honor its cleanup,
        # but never hand cancellation, truncation or a budget stop to its retry predicate.
        suppressed = (
            self.manager.__exit__(kind, error, tb)
            if self.manager is not None
            else isinstance(error, _RETRYABLE_PARSE_ERRORS) and not self._last()
        )
        if not isinstance(error, Exception) or isinstance(error, _TERMINAL):
            return False
        self.failure = error  # A custom policy can stop without re-raising.
        if self.received:
            return bool(suppressed)
        logger.error("API call failed on attempt %d (%s)", self.attempt, type(error).__name__)
        if hooks := self._listeners(HookName.COMPLETION_ERROR):
            hooks.emit_completion_error(error, **self.metadata(not suppressed))
        return bool(suppressed)

    def _record(self, response: Any) -> None:
        self.received = True
        raw_usage = getattr(response, "usage", None)
        budgeted = self.budget is not None
        charge = _usage_total_tokens(raw_usage, verify=True) if budgeted else 0
        valid_charge = charge is not None
        if hooks := self._listeners(HookName.COMPLETION_RESPONSE):
            hooks.emit_completion_response(response)
            raw_usage = getattr(response, "usage", None)
            valid_charge &= not budgeted or charge == _usage_total_tokens(raw_usage, verify=True)
        if not valid_charge or (raw_usage is None and not self.standalone):
            self.usage_complete = False
            return
        self._accumulate(response, raw_usage)

    def _accumulate(self, response: Any, raw_usage: Any) -> None:
        if self.attempt == 1 and (initial := _first_usage(raw_usage, self.provider is Provider.ANTHROPIC)) is not None:
            self.usage = initial
        else:
            self.usage_complete &= has_compatible_usage(response, self.usage)
            update_total_usage(response=response, total_usage=self.usage)
        if not self.usage_complete or not (hooks := self._listeners(HookName.COMPLETION_USAGE)):
            return
        usage = self.usage if type(hooks) is Hooks else _usage_snapshot(self.usage)
        hooks.emit_completion_usage(usage, attempt_number=self.attempt)

    def parse(self, response: Any, model: type[T_Model], context: Context, strict: bool, *, is_async: bool) -> T_Model:
        self._record(response)
        try:
            stream = self.kwargs.get("stream", False)
            parsed = (
                self.decoder._decode(response, model, Validation(context, strict, *self.selection), stream)
                if self.decoder is not None
                else parse(self.handlers.response_parser, response, model, context, strict, stream, is_async)
            )
            # Retry a synchronous stream only before its first snapshot reaches the caller.
            sync_stream = stream and not is_async and isinstance(parsed, Generator)
            if sync_stream and isinstance(model, type) and issubclass(model, PartialBase):
                with suppress(StopIteration):
                    parsed = owned(parsed, parsed.__iter__, next(parsed))
            logger.debug("Successfully parsed response on attempt %d", self.attempt)
            # No further retry can mutate this accumulator after success.
            return _finish(parsed, response, self.usage if self.usage_complete else None)
        except _RETRYABLE_PARSE_ERRORS as exc:
            self.reask(response, exc)
            raise

    def reask(self, response: Any, exc: Exception) -> None:
        logger.debug("Validation error on attempt %d (%s)", self.attempt, type(exc).__name__)
        self.failed.append(FailedAttempt(attempt_number=self.attempt, exception=exc, completion=response))
        error = None
        if self.budget is not None:
            error = _budget_error(
                self.budget, self.usage_complete, self.usage, self.attempt, response, self.kwargs, self.failed
            )
        if hooks := self._listeners(HookName.PARSE_ERROR):
            hooks.emit_parse_error(exc, **self.metadata(error is not None or self._last()))
        if error is not None:
            self._notify_last(error)
            raise error from exc
        self.kwargs = self.handlers.reask_handler(kwargs=self.kwargs, response=response, exception=exc)

    def _notify_last(self, error: Exception) -> None:
        if hooks := self._listeners(HookName.COMPLETION_LAST_ATTEMPT):
            hooks.emit_completion_last_attempt(error, **self.metadata(True))

    def exhausted(self, entry: str) -> NoReturn:
        cause = self.failure
        if cause is None:
            logger.error("Unexpected code path in %s", entry)
        else:
            logger.error("Max retries exceeded. Total attempts: %d (%s)", self.attempt, type(cause).__name__)
            self._notify_last(cause)
        raise InstructorRetryException(
            str(cause) if cause is not None else "Unknown error",
            last_completion=self.failed[-1].completion if self.failed else None,
            n_attempts=self.attempt,
            total_usage=self.usage,
            messages=extract_messages(self.kwargs),
            create_kwargs=self.kwargs,
            failed_attempts=self.failed,
        ) from cause


def _structured(
    model: type[T_Model] | None, budget: int | None, kwargs: Payload, handlers: ModeHandlers | None
) -> TypeGuard[type[T_Model]]:
    if handlers is None or budget is not None:
        reject_async_validators(model)
        _validate_token_budget(budget, response_model=model, kwargs=kwargs)
    return model is not None


def retry_sync_v2(
    func: Callable[..., Any],
    response_model: type[T_Model] | None,
    provider: Provider,
    mode: Mode,
    context: Context,
    max_retries: SyncRetry,
    args: tuple[Any, ...],
    kwargs: Payload,
    strict: bool,
    hooks: Hooks | None = None,
    token_budget: int | None = None,
    *,
    _handlers: ModeHandlers | None = None,
) -> T_Model:
    """Sync retry logic using v2 registry handlers."""
    if not _structured(response_model, token_budget, kwargs, _handlers):
        return func(*args, **kwargs)

    state = _RetryState(provider, mode, kwargs, max_retries, hooks, token_budget, _handlers)
    try:
        for attempt in state.policy:
            with state.begin(attempt):
                response = func(*args, **state.kwargs)
                return state.parse(response, response_model, context, strict, is_async=False)
    except _TERMINAL:
        raise
    except Exception as exc:
        state.failure = exc
    state.exhausted("retry_sync_v2")


def retry_sync(
    func: Callable[..., Any],
    response_model: type[T_Model] | None,
    args: Any,
    kwargs: Any,
    context: Context = None,
    max_retries: SyncRetry = 1,
    strict: bool | None = None,
    mode: Mode = Mode.TOOLS,
    provider: Provider = Provider.OPENAI,
    hooks: Hooks | None = None,
    token_budget: int | None = None,
) -> T_Model | None:
    strict = True if strict is None else strict
    return retry_sync_v2(
        func, response_model, provider, mode, context, max_retries, args, dict(kwargs), strict, hooks, token_budget
    )


async def retry_async(
    func: Callable[..., Any],
    response_model: type[T_Model] | None,
    args: Any,
    kwargs: Any,
    context: Context = None,
    max_retries: AsyncRetry = 1,
    strict: bool | None = None,
    mode: Mode = Mode.TOOLS,
    provider: Provider = Provider.OPENAI,
    hooks: Hooks | None = None,
    token_budget: int | None = None,
) -> T_Model | None:
    strict = True if strict is None else strict
    return await retry_async_v2(
        func, response_model, provider, mode, context, max_retries, args, dict(kwargs), strict, hooks, token_budget
    )


async def retry_async_v2(
    func: Callable[..., Awaitable[Any]],
    response_model: type[T_Model] | None,
    provider: Provider,
    mode: Mode,
    context: Context,
    max_retries: AsyncRetry,
    args: tuple[Any, ...],
    kwargs: Payload,
    strict: bool,
    hooks: Hooks | None = None,
    token_budget: int | None = None,
    *,
    _handlers: ModeHandlers | None = None,
) -> T_Model:
    """Async retry logic using v2 registry handlers."""
    if not _structured(response_model, token_budget, kwargs, _handlers):
        return await func(*args, **kwargs)

    state = _RetryState(provider, mode, kwargs, max_retries, hooks, token_budget, _handlers)
    try:
        async for attempt in _schedule(state.policy) if isinstance(state.policy, range) else state.policy:
            with state.begin(attempt):
                response = await func(*args, **state.kwargs)
                return state.parse(response, response_model, context, strict, is_async=True)
    except _TERMINAL:
        raise
    except Exception as exc:
        state.failure = exc
    state.exhausted("retry_async_v2")


_, __getattr__ = _public(
    globals(),
    ("tenacity", "Retrying", "AsyncRetrying", "retry_if_exception_type", "stop_after_attempt", "stop_after_delay"),
)
