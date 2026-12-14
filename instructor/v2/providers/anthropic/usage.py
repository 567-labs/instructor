"""Anthropic-specific usage helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from instructor.v2.core.usage import _accumulate_models, _usage_kind

if TYPE_CHECKING:
    from anthropic.types import Usage as AnthropicUsage


def initialize_usage() -> AnthropicUsage:
    """Create an empty Anthropic usage accumulator."""
    from anthropic.types import Usage as AnthropicUsage

    return AnthropicUsage(input_tokens=0, output_tokens=0, cache_read_input_tokens=0, cache_creation_input_tokens=0)


def update_total_usage(response_usage: Any, total_usage: Any) -> bool:
    """Accumulate Anthropic token usage into a running total when applicable."""
    if _usage_kind(response_usage, total_usage) != "messages":
        return False

    # Older SDKs store thinking counts in an extra dict. Other keys describe the latest attempt.
    previous = getattr(total_usage, "output_tokens_details", None)
    current = getattr(response_usage, "output_tokens_details", None)
    if isinstance(previous, dict) and isinstance(current, dict):
        before, now = previous.get("thinking_tokens"), current.get("thinking_tokens")
        if type(before) is int and type(now) is int:
            response_usage.output_tokens_details = {**current, "thinking_tokens": before + now}
    _accumulate_models(response_usage, total_usage)
    return True
