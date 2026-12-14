"""Track disjoint token charges and SDK-specific breakdowns across retries."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from contextlib import suppress
from copy import deepcopy as _usage_snapshot
from numbers import Real
from typing import TYPE_CHECKING, Any, Literal, TypeGuard, TypeVar, cast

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
_RESPONSES_TO_CHAT = {"input_tokens": "prompt_tokens", "output_tokens": "completion_tokens"}
_CHAT = dict.fromkeys(_RESPONSES_TO_CHAT.values(), 0)
_IO = dict.fromkeys(_RESPONSES_TO_CHAT, 0)
_CACHE_TOKENS = {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
_EMPTY_CHAT = {**_CHAT, "total_tokens": 0, **_DETAILS}
# Without a reported total, input and output are required and cache tokens are charged separately.
_MESSAGES = {**dict.fromkeys(_IO), **_CACHE_TOKENS}
_OPENAI = ("openai.types.completion_usage", "CompletionUsage")
_ANTHROPIC = ("anthropic.types.usage", "Usage")


def _first_usage(usage: Any, messages: bool = False) -> OpenAIUsage | AnthropicUsage | None:
    """Add a standard first record to zero without allocating and merging an empty total."""
    cls = type(usage)
    sdk, defaults = (_ANTHROPIC, _CACHE_TOKENS) if messages else (_OPENAI, _DETAILS)
    if cls is not loaded_type(*sdk) or usage.model_extra:
        return None
    fields = _initial_fields(usage.__dict__, messages)
    if fields is None:
        return None
    try:
        total = cls.__pydantic_validator__.validate_python(fields, strict=True)
    except ValueError:
        return None
    _fill_defaults(usage, total, defaults)
    return total


def _initial_fields(raw: dict[str, Any], messages: bool) -> dict[str, Any] | None:
    if messages:
        # Metadata needs a deep copy by the general accumulator.
        fields = {k: v for k, v in raw.items() if v is not None}
        return _CACHE_TOKENS | fields if all(type(v) in (int, str) for v in fields.values()) else None
    fields = raw | _DETAILS
    for name, defaults in _DETAILS.items():
        match raw.get(name):
            case None:
                continue
            case BaseModel() as detail if not detail.model_extra:
                fields[name] = defaults | {k: v for k, v in detail.__dict__.items() if v is not None}
            case _:
                return None
    return fields


def _fill_defaults(usage: BaseModel, total: BaseModel, defaults: Mapping[str, int | dict[str, int]]) -> None:
    """Copy missing fields from the validated total, preserving nested SDK records."""
    raw, validated = usage.__dict__, total.__dict__
    for name, default in defaults.items():
        match raw.get(name):
            case None if type(usage) is not type(total):
                setattr(usage, name, default)
            case None if isinstance(default, dict):
                raw[name] = type(validated[name]).__pydantic_validator__.validate_python(default)
                usage.__pydantic_fields_set__.add(name)
            case None:
                raw[name] = default
                usage.__pydantic_fields_set__.add(name)
            case detail if isinstance(default, dict):
                _fill_defaults(detail, validated[name], default)


def _token_sum(usage: Any, defaults: Mapping[str, int | None]) -> int | None:
    count = 0
    for name in defaults:
        value = getattr(usage, name, None)
        if value is None:
            value = defaults[name]
        if type(value) is not int or value < 0:
            return None
        count += value
    return count


def _usage_total_tokens(total_usage: Any, *, verify: bool = False) -> int | None:
    """Keep reported totals for accounting. Verify disjoint counters before authorizing a retry."""
    total = getattr(total_usage, "total_tokens", None)
    match total:
        case None:
            return _token_sum(total_usage, _MESSAGES)
        case _ if type(total) is not int or total < 0:
            return None
        case _ if not verify:
            return total
    # Cache and reasoning counts overlap with the reported total.
    chat = hasattr(total_usage, "prompt_tokens") or hasattr(total_usage, "completion_tokens")
    subtotal = _token_sum(total_usage, _CHAT if chat else _IO)
    return total if subtotal is not None and subtotal <= total else None


def _is_numeric(value: object) -> TypeGuard[Real]:
    return isinstance(value, Real) and not isinstance(value, bool)


def _usage_fields(response: BaseModel, total: BaseModel, supplied_only: bool) -> Iterable[str]:
    if supplied_only:
        return response.model_fields_set if isinstance(response, BaseModel) else ()
    fields = type(total).model_fields
    if type(total) is not type(response):
        fields = fields | type(response).model_fields
    return fields | (total.model_extra or {}) | (response.model_extra or {})


def _add_costs(usage: Any, total: BaseModel) -> None:
    """OpenRouter's upstream amounts are additive. Other extra fields are opaque."""
    current = getattr(usage, "cost_details", None)
    if not isinstance(current, dict) or not isinstance(previous := getattr(total, "cost_details", None), dict):
        return
    combined = current.copy()
    for key in ("upstream_inference_cost", "upstream_inference_prompt_cost", "upstream_inference_completions_cost"):
        match previous.get(key), current.get(key):
            case before, None if _is_numeric(before):
                combined[key] = before
            case before, now if _is_numeric(before) and _is_numeric(now):
                combined[key] = before + now
    usage.cost_details = combined


def _add_field(total: BaseModel, name: str, previous: Any, current: Any) -> Any:
    """Add counters, merge SDK records and replace opaque metadata."""
    match previous, current:
        case BaseModel(), BaseModel():
            _accumulate_models(current, previous)
            return current if type(current) is type(previous) else _usage_snapshot(previous)
        case BaseModel(), _:
            return _usage_snapshot(previous)
        case (None, _) | (_, BaseModel()):
            pass  # A new field or record replaces the old value.
        case _ if _is_numeric(current):
            value = (previous if _is_numeric(previous) else 0) + current
            setattr(total, name, value)
            return value
        case _ if _is_numeric(previous):
            return previous
    setattr(total, name, _usage_snapshot(current))
    return current


def _accumulate_models(response: BaseModel, total: BaseModel, *, supplied_only: bool = False) -> None:
    """Add counters and echo independent totals back to the latest SDK usage."""
    for name in _usage_fields(response, total, supplied_only):
        current, previous = getattr(response, name, None), getattr(total, name, None)
        match current:
            case None if previous is None:
                continue
            case None:
                merged = _usage_snapshot(previous)
            case _ if type(previous) is type(current) is int:
                merged = previous + current
                setattr(total, name, merged)
            case _:
                merged = _add_field(total, name, previous, current)
        # Distinguish False from 0 without marking unchanged defaults as explicitly set.
        if (type(merged), merged) != (type(current), current):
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
    for source, target in _RESPONSES_TO_CHAT.items():
        count = getattr(usage, source, None)
        value = getattr(total, target) + (count if type(count) is int else 0)
        setattr(total, target, value)
        setattr(usage, source, value)
        # Chat-only counters must stay out of Responses.
        detail: Any = getattr(usage, source + "_details", None)
        _accumulate_models(detail, getattr(total, target + "_details"), supplied_only=True)


def _usage_kind(usage: object, total: object) -> Literal["chat", "messages", "responses"] | None:
    chat = loaded_type(*_OPENAI)
    if isinstance(total, chat) and isinstance(usage, chat):
        return "chat"
    if isinstance(total, chat) and isinstance(usage, loaded_type("openai.types.responses", "ResponseUsage")):
        return "responses"
    if type(usage) is type(total) is loaded_type(*_ANTHROPIC):
        return "messages"
    groq = loaded_type("groq.types.completion_usage", "CompletionUsage")
    messages = (loaded_type(*_ANTHROPIC), loaded_type("anthropic.types.beta.beta_usage", "BetaUsage"))
    families = ((groq, "chat"), (messages, "messages"))
    return next((kind for sdk, kind in families if isinstance(total, sdk) and isinstance(usage, sdk)), None)


def has_compatible_usage(response: object, total_usage: object) -> bool:
    return _usage_kind(getattr(response, "usage", None), total_usage) is not None


def update_total_usage(response: T_Response, total_usage: BaseModel) -> T_Response:
    if response is None:
        return response
    usage: Any = getattr(response, "usage", None)
    match _usage_kind(usage, total_usage):
        case "chat":
            _add_costs(usage, total_usage)
            _accumulate_models(usage, total_usage)
        case "responses":
            _add_responses(usage, cast("OpenAIUsage", total_usage))
        case _:
            with suppress(ImportError):
                from instructor.v2.providers.anthropic.usage import update_total_usage as accumulate

                if accumulate(usage, total_usage):
                    return response
            logger.debug("No compatible response.usage found, token usage not updated.")
    return response
