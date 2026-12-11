"""Exercise the patch and legacy retry entry points against SDK-validated responses."""

from collections.abc import Callable
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import pytest
from hypothesis import given, strategies as st
from openai.types import CompletionUsage
from pydantic import BaseModel, ValidationError, ValidationInfo, field_validator

from instructor import Mode, Provider, patch
from instructor.cache import AutoCache
from instructor.v2.core.errors import IncompleteOutputException, InstructorRetryException
from instructor.v2.core.hooks import Hooks
from instructor.v2.core.patch import patch_v2
from instructor.v2.core.retry import _finalize_parsed_response, retry_async, retry_sync
from instructor.v2.core.usage import _accumulate_models, update_total_usage
from instructor.v2.dsl.iterable import IterableModel
from instructor.v2.dsl.parallel import ParallelBase
from instructor.v2.dsl.response_list import ListResponse
from instructor.v2.dsl.simple_type import ModelAdapter
from tests.coverage._openai import value_reply
from tests.coverage._streams import resolve
from tests.v2._answers import Value

MESSAGES = [{"role": "user", "content": "extract"}]


def record(n: int, tier: str | None) -> CompletionUsage:
    return CompletionUsage.model_validate(
        {
            "completion_tokens": n,
            "prompt_tokens": n * 2,
            "total_tokens": n * 3,
            "future_tokens": n * 4,
            "future_cost": n / 2,
            "completion_tokens_details": {
                "audio_tokens": n,
                "reasoning_tokens": n * 2,
                "accepted_prediction_tokens": n * 3,
                "rejected_prediction_tokens": n * 4,
            },
            "prompt_tokens_details": {
                "audio_tokens": n * 5,
                "cached_tokens": n * 6,
                "cache_write_tokens": n * 7,
                "vendor_write_tokens": n * 8,
            },
            **({"service_tier": tier} if tier is not None else {}),
        }
    )


@given(st.integers(0, 10**6), st.integers(0, 10**6), st.none() | st.text(max_size=30))
def test_usage_adds_nested_and_unknown_counters_but_prefers_the_latest_label(a, b, tier):
    """b45a1fc5, 545a0d3e, f69f6616, 450fd605 and 86af65d1."""
    total = record(a, "scale")
    raw = value_reply(1)
    raw.usage = current = record(b, tier)
    assert update_total_usage(raw, total) is raw
    assert raw.usage is current
    expected = record(a + b, tier if tier is not None else "scale")
    assert current == total == expected
    assert total.completion_tokens_details is not None and total.prompt_tokens_details is not None
    total.completion_tokens_details.audio_tokens = total.prompt_tokens_details.cached_tokens = -1
    assert current == expected


def test_patch_requires_a_target():
    without_target = cast(Callable[[], object], patch)
    with pytest.raises(ValueError, match="Either client or create must be provided"):
        without_target()


@pytest.mark.parametrize("backend", ["working", "uninstalled", "unsupported"])
async def test_patch_caching_and_backend_fallback(asynchronous, backend, monkeypatch):
    cache = Mock() if backend == "unsupported" else AutoCache()
    save = Mock(wraps=cache.set, side_effect=ModuleNotFoundError if backend == "uninstalled" else None)
    read = Mock(wraps=cache.get)
    monkeypatch.setattr(cache, "set", save)
    monkeypatch.setattr(cache, "get", read)
    send = (AsyncMock if asynchronous else Mock)(spec_set=[], return_value=value_reply(11))
    create = patch_v2(send, Provider.OPENAI, Mode.JSON, default_model="default")
    ttl: Any = "invalid" if backend == "uninstalled" else 45
    for _ in range(2):
        result = await resolve(create(Value, messages=MESSAGES, cache=cache, cache_ttl=ttl), asynchronous)
        assert isinstance(result, Value) and result.value == 11
    assert send.call_count == (1 if backend == "working" else 2)
    request = send.call_args.kwargs
    assert request["model"] == "default" and request["response_format"] == {"type": "json_object"}
    assert "cache" not in request and "cache_ttl" not in request
    assert read.call_count == (0 if backend == "unsupported" else 2)
    assert [c.kwargs["ttl"] for c in save.call_args_list] == {
        "unsupported": [],
        "working": [45],
        "uninstalled": [None, None],
    }[backend]


def test_patch_accepts_a_create_function():
    def send(**kwargs):
        assert kwargs["model"] == "override"
        return value_reply(7)

    create = patch(create=send, mode=Mode.JSON)
    assert create(Value, messages=MESSAGES, model="override").value == 7


async def run(send, model=Value, *, request=None, **options):
    asynchronous = isinstance(send, AsyncMock)
    retry = retry_async if asynchronous else retry_sync
    args = {"messages": MESSAGES, **(request or {})}
    result = retry(send, model, ("request-id",), args, mode=Mode.JSON, **options)
    return await resolve(result, asynchronous)


async def test_legacy_retry_forwards_raw_args_without_parsing(asynchronous):
    raw = object()
    send = (AsyncMock if asynchronous else Mock)(return_value=raw)
    assert await run(send, None, request={"timeout": 15}) is raw
    send.assert_called_once_with("request-id", messages=MESSAGES, timeout=15)


@given(number=st.integers(-1000, 1000))
async def test_nonstrict_retry_preserves_options_and_appends_one_correction(asynchronous, number):
    """209c06d2. Replay the SDK message using its content, never dictionary unpacking."""
    bad = value_reply("bad")
    send = (AsyncMock if asynchronous else Mock)(side_effect=[bad, value_reply(str(number))])
    hooks, failed = Hooks(), Mock()
    hooks.on("parse:error", failed)
    result = await run(send, request={"stream": True, "timeout": 30}, strict=False, hooks=hooks)
    assert result == Value(value=number) and send.call_count == 2
    for args, kwargs in send.call_args_list:
        assert args == ("request-id",) and kwargs["timeout"] == 30 and kwargs["stream"] is True
    first, assistant, last = send.call_args.kwargs["messages"]
    assert first == MESSAGES[0] and assistant == {"role": "assistant", "content": bad.choices[0].message.content}
    assert last["role"] == "user" and "Correct your JSON ONLY RESPONSE" in last["content"]
    assert failed.call_count == 1
    assert failed.call_args.kwargs == {"attempt_number": 1, "max_attempts": 2, "is_last_attempt": False}


async def test_legacy_defaults_are_strict_and_allow_one_retry(asynchronous):
    context = {"tenant": "a"}
    contexts = []

    class Contextual(Value):
        @field_validator("value", mode="before")
        @classmethod
        def observe(cls, value: Any, info: ValidationInfo):
            contexts.append(info.context)
            return value

    send = (AsyncMock if asynchronous else Mock)(return_value=value_reply("41"))
    hooks = Hooks()
    requests, responses, errors, last = Mock(), Mock(), Mock(), Mock()
    hooks.on("completion:kwargs", requests)
    hooks.on("completion:response", responses)
    hooks.on("parse:error", errors)
    hooks.on("completion:last_attempt", last)
    with pytest.raises(InstructorRetryException) as caught:
        await run(send, Contextual, context=context, hooks=hooks)
    assert send.call_count == requests.call_count == responses.call_count == errors.call_count == 2
    assert len(contexts) == 2 and all(c is context for c in contexts)
    assert all(c.args == ("request-id",) for c in send.call_args_list)
    assert requests.call_args_list[0].kwargs["messages"] == MESSAGES
    assert "Correct your JSON ONLY RESPONSE" in requests.call_args.kwargs["messages"][-1]["content"]
    assert caught.value.n_attempts == len(caught.value.failed_attempts or ()) == 2
    for attempt, error in enumerate(errors.call_args_list, 1):
        assert isinstance(error.args[0], ValidationError) and "valid integer" in str(error.args[0])
        assert error.kwargs == {"attempt_number": attempt, "max_attempts": 2, "is_last_attempt": attempt == 2}
    assert last.call_args_list == [errors.call_args]


async def test_truncated_stream_is_terminal(asynchronous):
    raw = value_reply("partial", "length")
    send = (AsyncMock if asynchronous else Mock)(return_value=raw)
    with pytest.raises(IncompleteOutputException) as caught:
        await run(send, request={"stream": True}, max_retries=3)
    assert caught.value.last_completion is raw
    send.assert_called_once()


async def test_api_errors_preserve_request_and_cause_without_hooks(asynchronous):
    fault = ConnectionError()
    send = (AsyncMock if asynchronous else Mock)(side_effect=fault)
    with pytest.raises(InstructorRetryException) as caught:
        await run(send, request={"timeout": 15}, max_retries=0)
    error = caught.value
    assert error.__cause__ is fault and error.n_attempts == 1
    assert error.last_completion is None and error.failed_attempts == []
    assert error.messages == MESSAGES and error.create_kwargs == {"messages": MESSAGES, "timeout": 15}
    send.assert_called_once_with("request-id", messages=MESSAGES, timeout=15)


@given(prior=st.one_of(st.none(), st.text()), billed=st.integers(0, 10**12), label=st.text())
def test_usage_accumulates_recursive_models_across_sdk_shape_changes(prior, billed, label) -> None:
    """bbddca17. A scalar or missing old counter must accept a new nested SDK model."""

    class Counters(BaseModel):
        billed: int
        label: str | None = None

    class Details(BaseModel):
        counters: Counters
        region: str

    class Usage(BaseModel):
        total: int
        details: Details | str | None = None

    total = Usage(total=0, details=prior)
    first = Usage(total=2, details=Details(counters=Counters(billed=billed, label=label), region="us"))

    _accumulate_models(first, total)

    assert isinstance(total.details, Details)
    assert total.details.counters.billed == billed
    assert total.details.counters.label == label
    assert total.details.region == "us"

    second = Usage(total=3)
    _accumulate_models(second, total)

    assert second.total == 5
    assert second.details == total.details
    assert second.details is not total.details


def test_finalize_converts_iterable_models_and_unwraps_simple_types() -> None:
    response = value_reply(0)
    iterable_type = IterableModel(Value)
    iterable = iterable_type.model_validate({"tasks": [Value(value=1), Value(value=2)]})

    finalized = _finalize_parsed_response(iterable, response)

    assert isinstance(finalized, ListResponse)
    assert list(finalized) == [Value(value=1), Value(value=2)]
    assert finalized.get_raw_response() is response

    adapter_type = cast(type[BaseModel], ModelAdapter[int])
    adapted = adapter_type.model_validate({"content": 19})
    assert _finalize_parsed_response(adapted, response) == 19

    from instructor.v2.providers.anthropic.handlers import AnthropicJSONHandler
    from instructor.v2.providers.mistral.handlers import MistralJSONSchemaHandler
    from instructor.v2.providers.openai.handlers import OpenAIToolsHandler

    for handler in (OpenAIToolsHandler(), AnthropicJSONHandler(), MistralJSONSchemaHandler()):
        finish = handler._finalize_parsed_result
        parsed = Value(value=3)
        assert finish(Value, response, parsed) is parsed and getattr(parsed, "_raw_response", None) is response
        assert finish(iterable_type, response, iterable) == list(finalized)
        assert finish(adapter_type, response, adapted) == 19
        assert finish(ParallelBase(Value), response, adapted) is adapted
        for opaque in (object(), "ready", {"value": 1}, [parsed], (parsed,)):
            assert finish(Value, response, opaque) is opaque


def test_a_handler_can_replace_the_model_but_cannot_bypass_validation(monkeypatch):
    from instructor.v2.core.registry import mode_registry
    from instructor.v2.validation.async_validators import async_model_validator

    class Replacement(Value):
        pass

    class Invalid(Value):
        @async_model_validator()
        async def check(self):
            return self

    calls = []

    def sdk(**kwargs):
        calls.append(kwargs)
        return value_reply(7)

    create = patch_v2(sdk, provider=Provider.OPENAI, mode=Mode.JSON)
    handlers = mode_registry.get_handlers(Provider.OPENAI, Mode.JSON)
    for target in (Replacement, Invalid):
        monkeypatch.setattr(handlers, "request_handler", lambda kwargs, cls=target, **_: (cls, kwargs))
        if target is Replacement:
            assert isinstance(create(response_model=Value), Replacement)
        else:
            with pytest.raises(ValueError, match="async validators"):
                create(response_model=Value)
    assert len(calls) == 1
