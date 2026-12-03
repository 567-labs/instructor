"""v2 retry mechanism using registry handlers.

Custom retry logic for v2 that uses registry's reask and response_parser
instead of v1's process_response.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Generator
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic import BaseModel, ValidationError
from tenacity import (
    AsyncRetrying,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    stop_after_delay,
)

from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from instructor.v2.core.budget import (
    _budget_error as _budget_error,
    _validate_token_budget as _validate_token_budget,
)
from instructor.v2.core.errors import (
    AsyncValidationError,
    FailedAttempt,
    IncompleteOutputException,
    InstructorRetryException,
    ResponseParsingError,
    TokenBudgetError,
)
from instructor.v2.dsl.iterable import IterableBase
from instructor.v2.dsl.partial import PartialBase
from instructor.v2.dsl.response_list import ListResponse
from instructor.v2.dsl.simple_type import AdapterBase
from instructor.v2.core.messages import extract_messages, isolate_retry_kwargs
from instructor.v2.core.usage import (
    _usage_snapshot as _usage_snapshot,
    _usage_total_tokens as _usage_total_tokens,
    has_compatible_usage,
    update_total_usage,
)
from instructor.v2.core.exceptions import RegistryValidationMixin
from instructor.v2.core.registry import ModeHandlers, mode_registry

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from instructor.v2.core.hooks import Hooks

logger = logging.getLogger("instructor.v2.retry")

T_Model = TypeVar("T_Model", bound=BaseModel)
_RETRYABLE_PARSE_ERRORS = (
    ValidationError,
    json.JSONDecodeError,
    AsyncValidationError,
    ResponseParsingError,
)


def _max_attempts(max_retries: int | Retrying | AsyncRetrying) -> int | None:
    return max(max_retries, 0) + 1 if isinstance(max_retries, int) else None


def _finalize_parsed_response(
    parsed: Any,
    response: Any,
    total_usage: Any | None = None,
) -> Any:
    usage = _usage_snapshot(total_usage) if total_usage is not None else None
    if isinstance(parsed, IterableBase):
        parsed = [task for task in parsed.tasks]
    if isinstance(parsed, AdapterBase):
        return parsed.content
    if isinstance(parsed, list) and not isinstance(parsed, ListResponse):
        return ListResponse.from_list(
            parsed,
            raw_response=response,
            total_usage=usage,
        )
    if isinstance(parsed, ListResponse):
        parsed._raw_response = response
        parsed._total_usage = usage
        return parsed
    if isinstance(parsed, BaseModel):
        parsed._raw_response = response  # type: ignore[attr-defined]
        if usage is not None:
            parsed._total_usage = usage  # type: ignore[attr-defined]
    return parsed


def _replay_first_partial(
    first: Any, stream: Generator[Any, None, None]
) -> Generator[Any, None, None]:
    try:
        yield None  # The retry loop primes cleanup before returning the stream.
        yield first
        yield from stream
    finally:
        stream.close()


def _initialize_usage(provider: Provider | Mode) -> Any:
    from openai.types.completion_usage import (
        CompletionTokensDetails,
        CompletionUsage,
        PromptTokensDetails,
    )

    total_usage: Any = CompletionUsage(
        completion_tokens=0,
        prompt_tokens=0,
        total_tokens=0,
        completion_tokens_details=CompletionTokensDetails(
            audio_tokens=0, reasoning_tokens=0
        ),
        prompt_tokens_details=PromptTokensDetails(audio_tokens=0, cached_tokens=0),
    )
    anthropic_modes = {
        Mode.ANTHROPIC_TOOLS,
        Mode.ANTHROPIC_REASONING_TOOLS,
        Mode.ANTHROPIC_JSON,
        Mode.ANTHROPIC_PARALLEL_TOOLS,
    }
    if provider is Provider.ANTHROPIC or provider in anthropic_modes:
        from instructor.v2.providers.anthropic.usage import initialize_usage

        total_usage = initialize_usage()
    return total_usage


Policy = TypeVar("Policy", Retrying, AsyncRetrying)


def _retry_policy(retries: int | Policy, factory: type[Policy], timeout: Any) -> Policy:
    if not isinstance(retries, int):
        return retries
    stop = stop_after_attempt(max(retries, 0) + 1)
    if isinstance(timeout, (int, float)):
        stop = stop | stop_after_delay(timeout)
    return factory(
        stop=stop, retry=retry_if_exception_type(_RETRYABLE_PARSE_ERRORS), reraise=True
    )


class _RetryState:
    """Request-local accounting and validation shared by both Tenacity loops."""

    def __init__(
        self,
        provider: Provider,
        mode: Mode,
        kwargs: dict[str, Any],
        retries: int | Retrying | AsyncRetrying,
        hooks: Hooks | None,
        budget: int | None,
        handlers: ModeHandlers | None,
    ) -> None:
        self.kwargs = isolate_retry_kwargs(kwargs)
        if handlers is None:
            RegistryValidationMixin.validate_mode_registration(provider, mode)
            handlers = mode_registry.get_handlers(provider, mode)
        self.handlers = handlers
        self.hooks = hooks
        self.budget = budget
        self.max_attempts = _max_attempts(retries)
        self.attempt = 0
        self.failed: list[FailedAttempt] = []
        self.usage = _initialize_usage(provider)
        self.usage_complete = True

    def metadata(self, last: bool) -> dict[str, Any]:
        return {
            "attempt_number": self.attempt,
            "max_attempts": self.max_attempts,
            "is_last_attempt": last,
        }

    def begin(self, number: int) -> None:
        self.attempt = number
        if self.hooks:
            self.hooks.emit_completion_arguments(**self.kwargs)

    def api_error(self, exc: Exception) -> None:
        logger.error(
            "API call failed on attempt %d (%s)", self.attempt, type(exc).__name__
        )
        if self.hooks:
            last = self.max_attempts is not None and (
                not isinstance(exc, ValidationError)
                or self.attempt >= self.max_attempts
            )
            self.hooks.emit_completion_error(exc, **self.metadata(last))

    def parse(
        self,
        response: Any,
        model: type[T_Model],
        context: dict[str, Any] | None,
        strict: bool,
        *,
        is_async: bool,
    ) -> T_Model:
        if self.hooks:
            self.hooks.emit_completion_response(response)
        available = has_compatible_usage(response, self.usage)
        self.usage_complete = self.usage_complete and available
        update_total_usage(response=response, total_usage=self.usage)
        if self.hooks and self.usage_complete:
            self.hooks.emit_completion_usage(
                _usage_snapshot(self.usage), attempt_number=self.attempt
            )

        try:
            stream = self.kwargs.get("stream", False)
            parsed = self.handlers.response_parser(
                response=response,
                response_model=model,
                validation_context=context,
                strict=strict,
                stream=stream,
                is_async=is_async,
            )
            if (
                not is_async
                and stream
                and isinstance(parsed, Generator)
                and isinstance(model, type)
                and issubclass(model, PartialBase)
            ):
                # Retry only before the first snapshot reaches the caller.
                try:
                    first = next(parsed)
                except StopIteration:
                    pass
                else:
                    replay = _replay_first_partial(first, parsed)
                    next(replay)  # Enter cleanup even if closed before iteration.
                    parsed = replay
            logger.debug("Successfully parsed response on attempt %d", self.attempt)
            return _finalize_parsed_response(
                parsed,
                response,
                total_usage=self.usage if self.usage_complete else None,
            )
        except IncompleteOutputException:
            raise
        except _RETRYABLE_PARSE_ERRORS as exc:
            self.reask(response, exc)
            raise

    def reask(self, response: Any, exc: Exception) -> None:
        logger.debug(
            "Validation error on attempt %d (%s)", self.attempt, type(exc).__name__
        )
        self.failed.append(
            FailedAttempt(
                attempt_number=self.attempt, exception=exc, completion=response
            )
        )
        error = _budget_error(
            token_budget=self.budget,
            usage_available=self.usage_complete,
            total_usage=self.usage,
            attempt_number=self.attempt,
            response=response,
            kwargs=self.kwargs,
            failed_attempts=self.failed,
        )
        if self.hooks:
            self.hooks.emit_parse_error(
                exc,
                **self.metadata(self.max_attempts == self.attempt or error is not None),
            )
        if error is not None:
            if self.hooks:
                self.hooks.emit_completion_last_attempt(error, **self.metadata(True))
            raise error from exc
        self.kwargs = self.handlers.reask_handler(
            kwargs=self.kwargs, response=response, exception=exc
        )

    def exhausted(self, exc: Exception | None = None) -> InstructorRetryException:
        if exc is not None:
            logger.error(
                "Max retries exceeded. Total attempts: %d (%s)",
                self.attempt,
                type(exc).__name__,
            )
            if self.hooks:
                self.hooks.emit_completion_last_attempt(exc, **self.metadata(True))
            message = str(exc)
        else:
            # A custom policy can finish without re-raising its last error.
            message = str(self.failed[-1].exception) if self.failed else "Unknown error"
        return InstructorRetryException(
            message,
            last_completion=self.failed[-1].completion if self.failed else None,
            n_attempts=self.attempt,
            total_usage=self.usage,
            messages=extract_messages(self.kwargs),
            create_kwargs=self.kwargs,
            failed_attempts=self.failed,
        )


def retry_sync_v2(
    func: Callable[..., Any],
    response_model: type[T_Model] | None,
    provider: Provider,
    mode: Mode,
    context: dict[str, Any] | None,
    max_retries: int | Retrying,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    strict: bool,
    hooks: Hooks | None = None,
    token_budget: int | None = None,
    *,
    _handlers: ModeHandlers | None = None,
) -> T_Model:
    """Sync retry logic using v2 registry handlers.

    Args:
        func: API function to call
        response_model: Pydantic model to extract
        provider: Provider enum
        mode: Mode enum
        context: Validation context
        max_retries: Maximum retries after the initial attempt, or Retrying instance
        args: Positional args for func
        kwargs: Keyword args for func
        strict: Strict validation mode
        hooks: Optional hooks
        token_budget: Positive cumulative token budget for validation retries

    Returns:
        Validated Pydantic model instance

    Raises:
        InstructorRetryException: If max retries exceeded
        TokenBudgetExceeded: If a failed attempt exhausts the retry budget
        TokenUsageUnavailableError: If a retry budget cannot be enforced
    """
    from instructor.v2.validation.async_validators import reject_async_validators

    reject_async_validators(response_model)
    _validate_token_budget(
        token_budget,
        response_model=response_model,
        kwargs=kwargs,
    )
    if response_model is None:
        # No structured output, just call the API
        return func(*args, **kwargs)

    state = _RetryState(
        provider, mode, kwargs, max_retries, hooks, token_budget, _handlers
    )
    policy = _retry_policy(max_retries, Retrying, kwargs.get("timeout"))
    try:
        for attempt in policy:
            with attempt:
                state.begin(attempt.retry_state.attempt_number)
                try:
                    response = func(*args, **state.kwargs)
                except IncompleteOutputException:
                    raise
                except Exception as exc:
                    state.api_error(exc)
                    raise
                return state.parse(
                    response, response_model, context, strict, is_async=False
                )
    except (IncompleteOutputException, TokenBudgetError):
        raise
    except Exception as exc:
        raise state.exhausted(exc) from exc
    logger.error("Unexpected code path in retry_sync_v2")
    raise state.exhausted()


def retry_sync(
    func: Callable[..., Any],
    response_model: type[T_Model] | None,
    args: Any,
    kwargs: Any,
    context: dict[str, Any] | None = None,
    max_retries: int | Retrying = 1,
    strict: bool | None = None,
    mode: Mode = Mode.TOOLS,
    provider: Provider = Provider.OPENAI,
    hooks: Hooks | None = None,
    token_budget: int | None = None,
) -> T_Model | None:
    """Compatibility wrapper for the public retry API."""
    strict_value = True if strict is None else strict
    return retry_sync_v2(
        func=func,
        response_model=response_model,
        provider=provider,
        mode=mode,
        context=context,
        max_retries=max_retries,
        args=tuple(args) if isinstance(args, tuple) else args,
        kwargs=dict(kwargs),
        strict=strict_value,
        hooks=hooks,
        token_budget=token_budget,
    )


async def retry_async(
    func: Callable[..., Any],
    response_model: type[T_Model] | None,
    args: Any,
    kwargs: Any,
    context: dict[str, Any] | None = None,
    max_retries: int | AsyncRetrying = 1,
    strict: bool | None = None,
    mode: Mode = Mode.TOOLS,
    provider: Provider = Provider.OPENAI,
    hooks: Hooks | None = None,
    token_budget: int | None = None,
) -> T_Model | None:
    """Compatibility wrapper for the public retry API."""
    strict_value = True if strict is None else strict
    return await retry_async_v2(
        func=func,
        response_model=response_model,
        provider=provider,
        mode=mode,
        context=context,
        max_retries=max_retries,
        args=tuple(args) if isinstance(args, tuple) else args,
        kwargs=dict(kwargs),
        strict=strict_value,
        hooks=hooks,
        token_budget=token_budget,
    )


async def retry_async_v2(
    func: Callable[..., Awaitable[Any]],
    response_model: type[T_Model] | None,
    provider: Provider,
    mode: Mode,
    context: dict[str, Any] | None,
    max_retries: int | AsyncRetrying,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    strict: bool,
    hooks: Hooks | None = None,
    token_budget: int | None = None,
    *,
    _handlers: ModeHandlers | None = None,
) -> T_Model:
    """Async retry logic using v2 registry handlers.

    Args:
        func: Async API function to call
        response_model: Pydantic model to extract
        provider: Provider enum
        mode: Mode enum
        context: Validation context
        max_retries: Maximum retries after the initial attempt, or AsyncRetrying instance
        args: Positional args for func
        kwargs: Keyword args for func
        strict: Strict validation mode
        hooks: Optional hooks
        token_budget: Positive cumulative token budget for validation retries

    Returns:
        Validated Pydantic model instance

    Raises:
        InstructorRetryException: If max retries exceeded
        TokenBudgetExceeded: If a failed attempt exhausts the retry budget
        TokenUsageUnavailableError: If a retry budget cannot be enforced
    """
    from instructor.v2.validation.async_validators import reject_async_validators

    reject_async_validators(response_model)
    _validate_token_budget(
        token_budget,
        response_model=response_model,
        kwargs=kwargs,
    )
    if response_model is None:
        # No structured output, just call the API
        return await func(*args, **kwargs)

    state = _RetryState(
        provider, mode, kwargs, max_retries, hooks, token_budget, _handlers
    )
    policy = _retry_policy(max_retries, AsyncRetrying, kwargs.get("timeout"))
    try:
        async for attempt in policy:
            with attempt:
                state.begin(attempt.retry_state.attempt_number)
                try:
                    response = await func(*args, **state.kwargs)
                except IncompleteOutputException:
                    raise
                except Exception as exc:
                    state.api_error(exc)
                    raise
                return state.parse(
                    response, response_model, context, strict, is_async=True
                )
    except (IncompleteOutputException, TokenBudgetError):
        raise
    except Exception as exc:
        raise state.exhausted(exc) from exc
    logger.error("Unexpected code path in retry_async_v2")
    raise state.exhausted()
