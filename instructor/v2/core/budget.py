"""Token-budget policy for the v2 runtime."""

from __future__ import annotations

from typing import Any

from instructor.v2.core.errors import FailedAttempt, TokenBudgetError, TokenBudgetExceeded, TokenUsageUnavailableError
from instructor.v2.core.messages import extract_messages
from instructor.v2.core.providers import Provider
from instructor.v2.core.usage import _usage_snapshot, _usage_total_tokens


def _validate_token_budget(
    token_budget: int | None, *, response_model: object, kwargs: dict[str, Any], provider: Provider | None = None
) -> None:
    match token_budget:
        case None:
            return
        case _ if provider is Provider.XAI:
            raise ValueError("token_budget is not supported for xAI requests")
        case int() if not isinstance(token_budget, bool):
            if token_budget <= 0:
                raise ValueError("token_budget must be greater than zero")
        case _:
            raise TypeError("token_budget must be a positive integer or None")
    if response_model is None or kwargs.get("stream"):
        raise ValueError("token_budget requires a structured response_model and does not support streaming responses")


def _budget_error(
    token_budget: int | None,
    usage_available: bool,
    total_usage: Any,
    attempt_number: int,
    response: Any,
    kwargs: dict[str, Any],
    failed_attempts: list[FailedAttempt],
) -> TokenBudgetError | None:
    if token_budget is None:
        return None

    used = _usage_total_tokens(total_usage, verify=True) if usage_available else None
    if used is None:
        error = TokenUsageUnavailableError
        reason = "Token budget cannot be enforced without verified token usage for every attempt"
    elif used >= token_budget:
        error = TokenBudgetExceeded
        reason = f"Token budget exhausted after {used} tokens across {attempt_number} attempts (budget: {token_budget})"
    else:
        return None
    return error(
        reason,
        budget=token_budget,
        last_completion=response,
        messages=extract_messages(kwargs),
        n_attempts=attempt_number,
        total_usage=_usage_snapshot(total_usage),
        create_kwargs=kwargs,
        failed_attempts=failed_attempts,
    )
