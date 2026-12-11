"""Track disjoint token charges and SDK-specific breakdowns across retries."""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterable
from copy import deepcopy as _usage_snapshot
from numbers import Real
from typing import TYPE_CHECKING, Any, TypeVar, cast

from pydantic import BaseModel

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


def _first_usage(usage: Any, messages: bool = False) -> OpenAIUsage | AnthropicUsage | None:
    """Add a standard first record to zero without allocating and merging an empty total."""
    module, name = (
        ("anthropic.types.usage", "Usage") if messages else ("openai.types.completion_usage", "CompletionUsage")
    )
    cls = type(usage)
    if cls is not getattr(sys.modules.get(module), name, None) or usage.model_extra:
        return None
    raw = usage.__dict__
    if messages:
        # These defaults are scalars. Nested and extra metadata need a deep copy.
        fields = _CACHE_TOKENS | {k: v for k, v in raw.items() if v is not None}
        if any(type(v) not in (int, str) for v in fields.values()):
            return None
    else:
        fields = raw | _DETAILS
        for name, defaults in _DETAILS.items():
            if (detail := raw.get(name)) is not None:
                if BaseModel not in type(detail).__mro__ or detail.model_extra:
                    return None
                fields[name] = defaults | {k: v for k, v in detail.__dict__.items() if v is not None}
    try:
        total = cls.__pydantic_validator__.validate_python(fields, strict=True)
    except ValueError:
        return None
    _fill_defaults(usage, total, messages)
    return total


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


def _usage_total_tokens(total_usage: Any, *, verify: bool = False) -> int | None:
    """Keep reported totals for accounting. Verify disjoint counters before authorizing a retry."""
    total = getattr(total_usage, "total_tokens", None)
    fields = ("input_tokens", "output_tokens", *_CACHE_TOKENS)
    if total is not None:
        if type(total) is not int or total < 0:
            return None
        if not verify:
            return total
        chat = hasattr(total_usage, "prompt_tokens") or hasattr(total_usage, "completion_tokens")
        fields = ("prompt_tokens", "completion_tokens") if chat else fields[:2]
    count = 0
    for key in fields:
        value = getattr(total_usage, key, None)
        if value is None and (total is not None or key in _CACHE_TOKENS):
            continue
        if type(value) is not int or value < 0:
            return None
        count += value
    if total is None:
        return count
    # Detailed cache and reasoning counts overlap with the input and output totals.
    return total if total >= count else None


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


def _accumulate_models(response: BaseModel, total: BaseModel, names: Iterable[str] | None = None) -> None:
    """Add counters and echo independent totals back to the latest SDK usage."""
    for name in _usage_fields(response, total) if names is None else names:
        current = getattr(response, name, None)
        previous = getattr(total, name, None)
        if previous is None and current is None:
            continue
        if current is None:
            setattr(response, name, _usage_snapshot(previous))
        elif isinstance(previous, BaseModel):
            if isinstance(current, BaseModel):
                _accumulate_models(current, previous)
            if type(current) is not type(previous):
                setattr(response, name, _usage_snapshot(previous))
        elif previous is not None and _is_numeric(current):
            value = (previous if _is_numeric(previous) else 0) + current
            setattr(total, name, value)
            if value != current or type(value) is not type(current):
                setattr(response, name, value)
        elif _is_numeric(previous) and not isinstance(current, BaseModel):
            setattr(response, name, previous)
        else:
            setattr(total, name, _usage_snapshot(current))


def _add_responses(usage: ResponseUsage, total: OpenAIUsage) -> None:
    """Map Responses counters without constructing and merging a second Chat record."""
    from openai.types.completion_usage import CompletionTokensDetails, PromptTokensDetails

    # Resolve the charge before echoing cumulative counts into this attempt.
    usage.total_tokens = total.total_tokens = total.total_tokens + (_usage_total_tokens(usage) or 0)
    if total.prompt_tokens_details is None:
        total.prompt_tokens_details = PromptTokensDetails(cached_tokens=0)
    if total.completion_tokens_details is None:
        total.completion_tokens_details = CompletionTokensDetails(reasoning_tokens=0)
    for source, target in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")):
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
    # A genuine SDK object already has its class loaded. Never import a
    # different SDK to decide whether a usage pair belongs to it.
    chat = getattr(sys.modules.get("openai.types.completion_usage"), "CompletionUsage", ())
    if isinstance(total, chat):
        if isinstance(usage, chat):
            return "chat"
        responses = sys.modules.get("openai.types.responses")
        if isinstance(usage, getattr(responses, "ResponseUsage", ())):
            return "responses"
    groq = getattr(sys.modules.get("groq.types.completion_usage"), "CompletionUsage", ())
    if isinstance(total, groq) and isinstance(usage, groq):
        return "chat"
    messages = (
        getattr(sys.modules.get("anthropic.types.usage"), "Usage", ()),
        getattr(sys.modules.get("anthropic.types.beta.beta_usage"), "BetaUsage", ()),
    )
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
        try:
            from instructor.v2.providers.anthropic.usage import update_total_usage as accumulate

            if accumulate(usage, total_usage):
                return response
        except ImportError:
            pass
        logger.debug("No compatible response.usage found, token usage not updated.")
    return response
