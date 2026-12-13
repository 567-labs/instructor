from __future__ import annotations

from logging import Logger
from reprlib import recursive_repr
from typing import Any, NamedTuple

from typing_extensions import Self, TypedDict, Unpack


def log_provider_initialization_error(
    logger: Logger, provider: str, error: Exception, provider_info: dict[str, Any], *, stacklevel: int = 2
) -> None:
    logger.error(
        "Error initializing %s client (%s)",
        provider,
        type(error).__name__,
        extra={**provider_info, "status": "error"},
        stacklevel=stacklevel,
    )


class InstructorError(Exception):
    """Base error with optional per-attempt diagnostics."""

    failed_attempts: list[FailedAttempt] | None = None

    @classmethod
    def from_exception(cls, exception: Exception, failed_attempts: list[FailedAttempt] | None = None) -> Self:
        """Create an InstructorError from another exception."""
        return cls(str(exception), failed_attempts=failed_attempts)

    def __init__(self, *args: Any, failed_attempts: list[FailedAttempt] | None = None, **kwargs: Any):
        self.failed_attempts = failed_attempts
        super().__init__(*args, **kwargs)

    def __reduce__(self) -> tuple[Any, ...]:
        # Keep the 1.x reconstructor. Apply state after memoization so an
        # attempt or argument may refer back to this very exception.
        return _restore_instructor_error, (type(self), (), {}), dict(self.__dict__, args=self.args)

    @recursive_repr()
    def __str__(self) -> str:
        message = super().__str__()
        if not self.failed_attempts:
            return message
        history = "\n\n".join(
            f'<generation number="{attempt.attempt_number}">\n'
            f"<exception>\n    {attempt.exception!s}\n</exception>\n"
            f"<completion>\n    {attempt.completion!s}\n</completion>\n</generation>"
            for attempt in self.failed_attempts
        )
        return (
            f"<failed_attempts>\n\n{history}\n\n</failed_attempts>\n\n"
            f"<last_exception>\n    {message}\n</last_exception>"
        )


def _restore_instructor_error(
    cls: type[InstructorError], args: tuple[Any, ...], state: dict[str, Any]
) -> InstructorError:
    error = cls.__new__(cls, *args)
    error.args = args
    error.__dict__.update(state)
    return error


class FailedAttempt(NamedTuple):
    """Number, failure, and raw completion of a single attempt."""

    attempt_number: int
    exception: Exception
    completion: Any | None = None


class IncompleteOutputException(InstructorError):
    """The provider stopped at a token limit or left a stream incomplete."""

    def __init__(
        self,
        *args: Any,
        last_completion: Any | None = None,
        message: str = "The output is incomplete due to a max_tokens length limit.",
        **kwargs: Any,
    ):
        self.last_completion = last_completion
        super().__init__(message, *args, **kwargs)


class _Refusal(IncompleteOutputException, AssertionError):
    """Terminal, and still catchable by older Chat tool callers."""


_BLOCKED = frozenset(
    "refusal content_filter guardrail_intervened content_filtered ERROR_TOXIC SAFETY RECITATION BLOCKLIST "
    "PROHIBITED_CONTENT SPII IMAGE_SAFETY IMAGE_PROHIBITED_CONTENT IMAGE_RECITATION MODEL_ARMOR".split()
)
_INTERRUPTED = frozenset({"ERROR", "ERROR_LIMIT", "USER_CANCEL", "TIMEOUT", "error", "pause_turn", "REASON_TIME_LIMIT"})
_LIMITS = frozenset({"length", "model_length", "max_tokens", "MAX_TOKENS", "model_context_window_exceeded"})


def check_stop(response: Any, reason: str | None, refusal: str | None = None) -> bool:
    """Reject explicit failures. Let streams flush complete items before reporting a length limit."""
    if (isinstance(refusal, str) and refusal) or reason in _BLOCKED:
        raise _Refusal(last_completion=response, message=f"Unable to generate a response due to {refusal or reason}")
    if reason in _INTERRUPTED:
        raise IncompleteOutputException(last_completion=response, message=f"Provider stopped with {reason}.")
    return reason in _LIMITS


def require_complete(response: Any, reason: str | None, refusal: str | None = None) -> None:
    """Reject truncation immediately for a non-streaming response."""
    if check_stop(response, reason, refusal):
        raise IncompleteOutputException(last_completion=response)


class _AttemptDetails(TypedDict, total=False):
    last_completion: Any
    messages: list[Any] | None
    create_kwargs: dict[str, Any] | None
    failed_attempts: list[FailedAttempt] | None


class InstructorRetryException(InstructorError):
    """Retry exhaustion. Retains the request, completion, usage and failures."""

    def __init__(self, *args: Any, n_attempts: int, total_usage: Any, **details: Unpack[_AttemptDetails]):
        self.n_attempts = n_attempts
        self.total_usage = total_usage
        self.last_completion = details.pop("last_completion", None)
        self.messages = details.pop("messages", None)
        self.create_kwargs = details.pop("create_kwargs", None)
        super().__init__(*args, **details)


class TokenBudgetError(InstructorRetryException):
    """Base class for retry termination caused by a token budget."""

    def __init__(self, *args: Any, budget: int, n_attempts: int, total_usage: Any, **details: Unpack[_AttemptDetails]):
        self.budget = budget
        super().__init__(*args, n_attempts=n_attempts, total_usage=total_usage, **details)


class TokenBudgetExceeded(TokenBudgetError):
    """The next retry would exceed the token budget."""


class TokenUsageUnavailableError(TokenBudgetError):
    """Raised when a retry budget cannot be enforced without usage metadata."""


class ValidationError(InstructorError):
    """Instructor could not validate the provider's response."""


class ProviderError(InstructorError):
    """Provider-specific request failure."""

    def __init__(self, provider: str, message: str, *args: Any, **kwargs: Any):
        self.provider = provider
        super().__init__(f"{provider}: {message}", *args, **kwargs)


class ConfigurationError(InstructorError):
    """Invalid Instructor configuration."""


class ModeError(InstructorError):
    """Unsupported mode. See valid_modes for the provider's alternatives."""

    def __init__(self, mode: str, provider: str, valid_modes: list[str], *args: Any, **kwargs: Any):
        self.mode = mode
        self.provider = provider
        self.valid_modes = valid_modes
        message = f"Invalid mode '{mode}' for provider '{provider}'. Valid modes: {', '.join(valid_modes)}"
        super().__init__(message, *args, **kwargs)


class ClientError(InstructorError):
    """Exception raised for client initialization or usage errors."""


# Run InstructorError before the built-in initializer so it consumes retry diagnostics.
class AsyncValidationError(InstructorError, ValueError):
    """Exception raised during async validation."""

    def __init__(self, message: str, *args: Any, errors: list[ValueError] | None = None, **kwargs: Any):
        self.errors = errors if errors is not None else []
        super().__init__(message, *args, **kwargs)


class ResponseParsingError(InstructorError, ValueError):
    """The provider response did not have the expected shape."""

    def __init__(
        self, message: str, *args: Any, mode: str | None = None, raw_response: Any | None = None, **kwargs: Any
    ):
        self.mode = mode
        self.raw_response = raw_response
        context = f" (mode: {mode})" if mode else ""
        super().__init__(f"{message}{context}", *args, **kwargs)


def malformed(response: object, mode: str, reason: str) -> ResponseParsingError:
    """Every provider shape error retains the original payload and mode."""
    return ResponseParsingError(reason, mode=mode, raw_response=response)


class MultimodalError(InstructorError, ValueError):
    """An image, document or audio input could not be processed."""

    def __init__(
        self, message: str, *args: Any, content_type: str | None = None, file_path: str | None = None, **kwargs: Any
    ):
        self.content_type = content_type
        self.file_path = file_path
        context = [f"content_type: {content_type}"] if content_type else []
        if file_path:
            context.append(f"file: {file_path}")
        super().__init__(f"{message} ({', '.join(context)})" if context else message, *args, **kwargs)


# The legacy package exports every declared InstructorError and its history record.
_EXCEPTIONS = tuple(
    name
    for name, cls in globals().items()
    if not name.startswith("_") and isinstance(cls, type) and issubclass(cls, (InstructorError, FailedAttempt))
)
