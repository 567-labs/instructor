"""Track disjoint token charges and SDK-specific breakdowns across retries."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from contextlib import suppress
from copy import deepcopy as _usage_snapshot
from numbers import Real
from typing import TYPE_CHECKING, Any, TypeVar, cast

from pydantic import BaseModel

from instructor._optional import loaded_type

if TYPE_CHECKING:
    from anthropic.types import Usage as AnthropicUsage
    from openai.types import CompletionUsage as OpenAIUsage
    from openai.types.responses import ResponseUsage

logger = logging.getLogger("instructor")
T_Response = TypeVar("T_Response")


# Only these counters have historically been reported as zero when omitted.
_DETAILS = {
    "completion_tokens_details": {"audio_tokens": 0, "reasoning_tokens": 0},
    "prompt_tokens_details": {"audio_tokens": 0, "cached_tokens": 0},
}
_EMPTY_CHAT = {"completion_tokens": 0, "prompt_tokens": 0, "total_tokens": 0, **_DETAILS}
_CACHE_TOKENS = {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
_IO = ("input_tokens", "output_tokens")
_CHAT = ("prompt_tokens", "completion_tokens")
_MESSAGES = (*_IO, *_CACHE_TOKENS)
_OPENAI = ("openai.types.completion_usage", "CompletionUsage")
_ANTHROPIC = ("anthropic.types.usage", "Usage")


def _first_usage(usage: Any, messages: bool = False) -> OpenAIUsage | AnthropicUsage | None:
    """Add a standard first record to zero without allocating and merging an empty total."""
    cls = type(usage)
    if cls is not loaded_type(*(_ANTHROPIC if messages else _OPENAI)) or usage.model_extra:
        return None
    fields = _initial_fields(usage.__dict__, messages)
    if fields is None:
        return None
    try:
        total = cls.__pydantic_validator__.validate_python(fields, strict=True)
    except ValueError:
        return None
    _fill_defaults(usage, total, messages)
    return total


def _initial_fields(raw: dict, messages: bool) -> dict | None:
    if messages:
        # Metadata needs a deep copy by the general accumulator.
        fields = _CACHE_TOKENS | {k: v for k, v in raw.items() if v is not None}
        return fields if all(type(v) in (int, str) for v in fields.values()) else None
    fields = raw | _DETAILS
    for name, defaults in _DETAILS.items():
        detail = raw.get(name)
        if detail is None:
            continue
        if BaseModel not in type(detail).__mro__ or detail.model_extra:
            return None
        fields[name] = defaults | {k: v for k, v in detail.__dict__.items() if v is not None}
    return fields


def _fill_defaults(usage: Any, total: Any, messages: bool) -> None:
    """Echo validated defaults without replacing existing detail records."""
    raw = usage.__dict__
    for name, default in (_CACHE_TOKENS if messages else _DETAILS).items():
        if (detail := raw.get(name)) is None:
            raw[name] = 0 if messages else type(total.__dict__[name]).__pydantic_validator__.validate_python(default)
            usage.__pydantic_fields_set__.add(name)
        elif isinstance(default, dict):
            for key, value in default.items():
                if detail.__dict__.get(key) is None:
                    setattr(detail, key, value)


def _token_sum(usage: Any, fields: tuple[str, ...], *, partial: bool = False) -> int | None:
    count = 0
    for key in fields:
        value = getattr(usage, key, None)
        if value is None and (partial or key in _CACHE_TOKENS):
            continue
        if type(value) is not int or value < 0:
            return None
        count += value
    return count


def _usage_total_tokens(total_usage: Any, *, verify: bool = False) -> int | None:
    """Keep reported totals for accounting. Verify disjoint counters before authorizing a retry."""
    total = getattr(total_usage, "total_tokens", None)
    if total is None:
        return _token_sum(total_usage, _MESSAGES)
    if type(total) is not int or total < 0:
        return None
    if not verify:
        return total
    # Cache and reasoning counts overlap with the reported total.
    chat = hasattr(total_usage, "prompt_tokens") or hasattr(total_usage, "completion_tokens")
    subtotal = _token_sum(total_usage, _CHAT if chat else _IO, partial=True)
    return total if subtotal is not None and subtotal <= total else None


def _is_numeric(value: object) -> bool:
    return type(value) is int or (isinstance(value, Real) and not isinstance(value, bool))


def _usage_fields(response: BaseModel, total: BaseModel) -> Iterable[str]:
    names = type(total).model_fields
    if type(total) is type(response) and not (response.model_extra or total.model_extra):
        return names
    return set(names).union(type(response).model_fields, response.model_extra or (), total.model_extra or ())


def _costs(previous: dict, current: dict) -> dict:
    """OpenRouter's upstream amounts are additive. Other extra fields are opaque."""
    combined = current.copy()
    for key in ("upstream_inference_cost", "upstream_inference_prompt_cost", "upstream_inference_completions_cost"):
        before, now = previous.get(key), current.get(key)
        if _is_numeric(before) and (now is None or _is_numeric(now)):
            combined[key] = before if now is None else before + now
    return combined


def _add_field(total: BaseModel, name: str, previous: Any, current: Any) -> Any:
    """Update the total and return what the latest reply should expose."""
    if isinstance(previous, BaseModel):
        if isinstance(current, BaseModel):
            _accumulate_models(current, previous)
        return current if type(current) is type(previous) else _usage_snapshot(previous)
    if previous is not None and _is_numeric(current):
        value = (previous if _is_numeric(previous) else 0) + current
        setattr(total, name, value)
        return current if type(value) is type(current) and value == current else value
    if _is_numeric(previous) and not isinstance(current, BaseModel):
        return previous
    setattr(total, name, _usage_snapshot(current))
    return current


def _accumulate_models(response: BaseModel, total: BaseModel, names: Iterable[str] | None = None) -> None:
    """Add counters and echo independent totals back to the latest SDK usage."""
    for name in _usage_fields(response, total) if names is None else names:
        current, previous = getattr(response, name, None), getattr(total, name, None)
        if current is None and previous is None:
            continue
        merged = _usage_snapshot(previous) if current is None else _add_field(total, name, previous, current)
        if merged is not current:
            setattr(response, name, merged)


def _add_responses(usage: ResponseUsage, total: OpenAIUsage) -> None:
    """Map Responses counters without constructing and merging a second Chat record."""
    from openai.types.completion_usage import CompletionTokensDetails, PromptTokensDetails

    # Resolve the charge before echoing cumulative counts into this attempt.
    usage.total_tokens = total.total_tokens = total.total_tokens + (_usage_total_tokens(usage) or 0)
    if total.prompt_tokens_details is None:
        total.prompt_tokens_details = PromptTokensDetails(cached_tokens=0)
    if total.completion_tokens_details is None:
        total.completion_tokens_details = CompletionTokensDetails(reasoning_tokens=0)
    for source, target in zip(_IO, _CHAT, strict=True):
        count = getattr(usage, source, None)
        value = getattr(total, target) + (count if type(count) is int else 0)
        setattr(total, target, value)
        setattr(usage, source, value)
        detail = getattr(usage, source + "_details", None)
        if isinstance(detail, BaseModel):
            # Cache writes and reasoning are breakdowns of the charge. Do not
            # copy fields unique to Chat (e.g. audio_tokens) into Responses.
            _accumulate_models(detail, getattr(total, target + "_details"), detail.model_fields_set)


def _usage_kind(usage: object, total: object) -> str | None:
    chat = loaded_type(*_OPENAI)
    if isinstance(total, chat) and isinstance(usage, chat):
        return "chat"
    if isinstance(total, chat) and isinstance(usage, loaded_type("openai.types.responses", "ResponseUsage")):
        return "responses"
    groq = loaded_type("groq.types.completion_usage", "CompletionUsage")
    if isinstance(total, groq) and isinstance(usage, groq):
        return "chat"
    messages = (loaded_type(*_ANTHROPIC), loaded_type("anthropic.types.beta.beta_usage", "BetaUsage"))
    if isinstance(total, messages) and isinstance(usage, messages):
        return "messages"
    return None


def has_compatible_usage(response: object, total_usage: object) -> bool:
    return _usage_kind(getattr(response, "usage", None), total_usage) is not None


def update_total_usage(response: T_Response, total_usage: BaseModel) -> T_Response:
    if response is None:
        return response
    usage: Any = getattr(response, "usage", None)
    kind = _usage_kind(usage, total_usage)
    if kind == "chat":
        before, now = getattr(total_usage, "cost_details", None), getattr(usage, "cost_details", None)
        if isinstance(before, dict) and isinstance(now, dict):
            usage.cost_details = _costs(before, now)
        _accumulate_models(usage, total_usage)
    elif kind == "responses":
        _add_responses(usage, cast("OpenAIUsage", total_usage))
    else:
        with suppress(ImportError):
            from instructor.v2.providers.anthropic.usage import update_total_usage as accumulate

            if accumulate(usage, total_usage):
                return response
        logger.debug("No compatible response.usage found, token usage not updated.")
    return response
