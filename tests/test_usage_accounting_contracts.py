"""Usage is cumulative for retries, per-row for batches and historical on cache hits."""

from __future__ import annotations

import json
from typing import Any

import pytest
from hypothesis import given, strategies as st
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.responses import Response, ResponseUsage
from pydantic import BaseModel, ConfigDict

from instructor.v2.core.providers import Provider
from instructor.v2.core.retry import _initialize_usage, _usage_snapshot, _usage_total_tokens
from instructor.v2.core.usage import _accumulate_models, _first_usage, has_compatible_usage, update_total_usage
from tests.coverage._openai import chat_completion


def anthropic_message(usage: dict[str, Any]) -> Any:
    types = pytest.importorskip("anthropic.types")
    from tests.coverage._anthropic import message

    return message(usage=types.Usage.model_validate(usage))


def test_openai_subsets_are_not_added_again_to_total() -> None:
    usage = CompletionUsage.model_validate(
        {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "prompt_tokens_details": {"cached_tokens": 80, "audio_tokens": 10},
            "completion_tokens_details": {
                "reasoning_tokens": 30,
                "accepted_prediction_tokens": 5,
                "rejected_prediction_tokens": 3,
            },
            "is_billable": True,
        }
    )
    total = _initialize_usage(Provider.OPENAI)
    for _ in range(2):
        update_total_usage(chat_completion(usage=usage.model_copy(deep=True)), total)
    assert _usage_total_tokens(total) == 300
    assert total.prompt_tokens_details.cached_tokens == 160
    assert total.completion_tokens_details.reasoning_tokens == 60
    assert total.model_extra["is_billable"] is True


_count = st.integers(0, 1_000_000)


@pytest.mark.parametrize("responses", [False, True])
@given(attempts=st.lists(st.tuples(*[_count | st.none()] * 3), min_size=1, max_size=8), omit=st.booleans())
def test_missing_counts_do_not_erase_previous_usage(responses, attempts, omit):
    """4cd06cda, 422d9f52. Compatible endpoints can omit even SDK-required counters."""
    total = CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    usage_type, reply_type, names = (
        (ResponseUsage, Response, ("input_tokens", "output_tokens"))
        if responses
        else (CompletionUsage, ChatCompletion, ("prompt_tokens", "completion_tokens"))
    )
    read = written = charged = 0
    for prompt, output, reported in attempts:
        pairs = zip((*names, "total_tokens"), (prompt, output, reported), strict=True)
        fields = {key: value for key, value in pairs if value is not None or not omit}
        usage = usage_type.model_construct(**fields)
        response = reply_type.model_construct(usage=usage)
        minimum = (prompt or 0) + (output or 0)
        infer = responses and reported is None and prompt is not None and output is not None
        count = minimum if infer else reported
        assert _usage_total_tokens(usage) == count
        assert _usage_total_tokens(usage, verify=True) == (count if count is not None and count >= minimum else None)
        read += prompt or 0
        written += output or 0
        charged += count or 0
        update_total_usage(response, total)
        assert total.prompt_tokens == getattr(usage, names[0]) == read
        assert total.completion_tokens == getattr(usage, names[1]) == written
        assert total.total_tokens == usage.total_tokens == charged


@given(st.lists(st.tuples(_count, _count, _count, _count, st.booleans()), min_size=1, max_size=16))
def test_openai_responses_api_usage_accumulates_into_chat_total(attempts) -> None:
    """422d9f52. Every prefix has the same counts in the Chat total and latest Responses reply."""
    total = CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    read = written = cached = writes = reasoning = 0
    for prompt, output, cache, think, details in attempts:
        fields = dict(
            input_tokens=prompt + cache, output_tokens=output + think, total_tokens=prompt + cache + output + think
        )
        if details:
            usage = ResponseUsage.model_validate(
                {
                    **fields,
                    "input_tokens_details": {"cached_tokens": cache, "cache_write_tokens": prompt // 2},
                    "output_tokens_details": {"reasoning_tokens": think},
                }
            )
            writes += prompt // 2
            cached += cache
            reasoning += think
        else:
            usage = ResponseUsage.model_construct(**fields)
        read += prompt + cache
        written += output + think
        response = Response.model_construct(usage=usage)
        assert has_compatible_usage(response, total)
        assert update_total_usage(response, total) is response
        assert usage.input_tokens == total.prompt_tokens == read
        assert usage.output_tokens == total.completion_tokens == written
        assert usage.total_tokens == _usage_total_tokens(total) == read + written
        assert total.prompt_tokens_details and total.prompt_tokens_details.cached_tokens == cached
        assert total.completion_tokens_details and total.completion_tokens_details.reasoning_tokens == reasoning
        if details:
            assert usage.input_tokens_details.cached_tokens == cached
            assert (
                usage.input_tokens_details.cache_write_tokens
                == total.prompt_tokens_details.cache_write_tokens
                == writes
            )
            assert "audio_tokens" not in usage.input_tokens_details.model_dump()
            assert usage.output_tokens_details.reasoning_tokens == reasoning


@given(st.lists(st.tuples(_count, _count, _count, st.booleans()), min_size=1, max_size=12))
def test_anthropic_totals_count_caches_once_and_echo_nested_details(attempts):
    from instructor.v2.providers.anthropic.usage import initialize_usage, update_total_usage as accumulate

    total = initialize_usage()
    assert _usage_total_tokens(total) == 0
    assert total.cache_creation_input_tokens == total.cache_read_input_tokens == 0
    total.cache_creation_input_tokens = total.cache_read_input_tokens = None
    read = written = cache = 0
    for n, (prompt, output, size, present) in enumerate(attempts, 1):
        fields = dict(
            input_tokens=prompt,
            output_tokens=output,
            output_tokens_details={"thinking_tokens": output},
            server_tool_use={"web_fetch_requests": 1, "web_search_requests": 2},
        )
        if present:
            fields.update(
                cache_read_input_tokens=size,
                cache_creation_input_tokens=3 * size,
                cache_creation={"ephemeral_1h_input_tokens": size, "ephemeral_5m_input_tokens": 2 * size},
            )
            cache += size
        usage = anthropic_message(fields).usage
        assert accumulate(usage, total)
        read += prompt
        written += output
        assert _usage_total_tokens(total) == read + written + 4 * cache
        assert (total.input_tokens, total.output_tokens) == (read, written)
        assert usage.model_dump() == total.model_dump()
        assert total.model_dump()["output_tokens_details"]["thinking_tokens"] == written
        assert total.server_tool_use and total.server_tool_use.web_fetch_requests == n
        assert total.server_tool_use.web_search_requests == 2 * n
        if total.cache_creation:
            assert total.cache_creation.ephemeral_1h_input_tokens == cache
            assert total.cache_creation.ephemeral_5m_input_tokens == 2 * cache
    assert not accumulate(usage, object()) and not accumulate(object(), total)


_detail = _count | st.booleans() | st.none()


@given(previous=_detail, current=_detail)
def test_legacy_anthropic_details_only_add_integer_counts(previous, current):
    from instructor.v2.providers.anthropic.usage import initialize_usage, update_total_usage as accumulate

    total = initialize_usage()
    for count, tag in [(previous, "old"), (current, "new")]:
        usage = anthropic_message({"input_tokens": 1, "output_tokens": 2}).usage
        usage.output_tokens_details = {"thinking_tokens": count, "metadata": tag}
        assert accumulate(usage, total)
    expected = previous + current if type(previous) is int and type(current) is int else current
    for value in (total, usage):
        assert value.input_tokens == 2 and value.output_tokens == 4
        details = value.output_tokens_details
        assert isinstance(details, dict) and details == {"thinking_tokens": expected, "metadata": "new"}
        assert type(details["thinking_tokens"]) is type(expected)
    assert total.output_tokens_details is not usage.output_tokens_details


@pytest.mark.parametrize("provider", [Provider.OPENAI, Provider.ANTHROPIC])
def test_supported_usage_keeps_sdk_identity_and_isolates_snapshots(provider: Provider) -> None:
    if provider is Provider.ANTHROPIC:
        response = anthropic_message({"input_tokens": 10, "output_tokens": 5})
    else:
        response = chat_completion(usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15))
    usage_type = type(response.usage)
    total = _initialize_usage(provider)
    assert update_total_usage(response, total) is response
    assert type(response.usage) is usage_type
    assert _usage_total_tokens(total) == 15
    snapshot = _usage_snapshot(total)
    assert snapshot.model_dump() == total.model_dump()
    update_total_usage(response.model_copy(deep=True), total)
    assert _usage_total_tokens(total) == 30
    assert _usage_total_tokens(snapshot) == 15


def test_absent_responses_sdk_leaves_unknown_usage_unchanged(monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "openai.types.responses", None)
    total = CompletionUsage(prompt_tokens=2, completion_tokens=1, total_tokens=3)
    response = SimpleNamespace(usage=SimpleNamespace(custom_tokens=5))
    assert not has_compatible_usage(response, total)
    assert update_total_usage(response, total) is response
    assert total.total_tokens == 3


@pytest.mark.parametrize(
    "payload",
    [
        {"metadata": {"nested": []}},
        {"prompt_tokens_details": {"other": [1]}},
        {"total_tokens": "bad"},
        {"completion_tokens_details": "unknown"},
    ],
)
def test_nonstandard_usage_is_handled_by_the_general_accumulator(payload):
    fields: dict[str, Any] = {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3, **payload}
    raw = CompletionUsage.model_construct(**fields)
    assert _first_usage(raw) is None


def test_extra_metadata_and_upgraded_detail_types_stay_independent():
    class Old(BaseModel):
        model_config = ConfigDict(extra="allow")
        count: int

    class New(Old):
        cost: float

    class Envelope(BaseModel):
        details: Any

    total = Envelope(details=Old(count=1))
    current = Envelope(details=New.model_validate({"count": 2, "cost": 0.2, "metadata": [1]}))
    _accumulate_models(current, total)
    current.details.metadata.clear()
    _accumulate_models(Envelope(details=New(count=1, cost=0.5)), total)
    assert total.details.model_dump() == {"count": 4, "cost": 0.7, "metadata": [1]}


def test_malformed_counter_does_not_erase_prior_usage():
    class Usage(BaseModel):
        count: Any
        details: Any

    total = Usage(count=4, details=Usage(count=3, details=None))
    malformed = Usage(count=False, details="unknown")
    _accumulate_models(malformed, total)
    assert malformed.count == 4
    assert malformed.details.count == 3
    assert malformed.details is not total.details


def test_opaque_anthropic_details_require_the_full_accumulator():
    from anthropic.types import Usage

    usage = Usage.model_construct(input_tokens=1, output_tokens=2, server_tool_use={"web_search_requests": 3})
    assert _first_usage(usage, messages=True) is None


@pytest.mark.parametrize("provider", [Provider.GROQ, Provider.ANTHROPIC])
@given(attempts=st.lists(st.tuples(_count, _count), min_size=1, max_size=6))
def test_native_and_beta_usage_accumulates_without_losing_provider_fields(provider, attempts):
    from anthropic.types.beta import BetaMessage, BetaUsage
    from groq.types.chat import ChatCompletion as GroqCompletion
    from groq.types.completion_usage import CompletionUsage as GroqUsage

    total = _initialize_usage(provider)
    charged = 0
    for prompt, output in attempts:
        if provider == Provider.GROQ:
            record = GroqUsage(
                prompt_tokens=prompt, completion_tokens=output, total_tokens=prompt + output, queue_time=0.5
            )
            response = GroqCompletion.model_construct(usage=record)
        else:
            record = BetaUsage(input_tokens=prompt, output_tokens=output, cache_read_input_tokens=1)
            response = BetaMessage.model_construct(usage=record)
        assert has_compatible_usage(response, total)
        update_total_usage(response, total)
        charged += prompt + output + (provider == Provider.ANTHROPIC)
        assert _usage_total_tokens(total, verify=True) == _usage_total_tokens(record) == charged
    if provider == Provider.GROQ:
        assert total.queue_time == 0.5 * len(attempts)


@given(st.lists(st.integers(0, 1000), min_size=2, max_size=8))
def test_upstream_costs_add_without_summing_metadata(charges):
    total = _initialize_usage(Provider.OPENAI)
    for i, charge in enumerate(charges):
        details = {"upstream_inference_cost": charge / 4, "revision": i}
        if i == 0:
            details["upstream_inference_prompt_cost"] = 0.125
        fields = dict(prompt_tokens=1, completion_tokens=0, total_tokens=1, cost=charge / 4, cost_details=details)
        update_total_usage(chat_completion(usage=CompletionUsage.model_validate(fields)), total)
    assert total.cost_details == dict(
        upstream_inference_cost=sum(charges) / 4, upstream_inference_prompt_cost=0.125, revision=i
    )
    assert total.cost == sum(charges) / 4


@given(_count)
def test_independent_usage_listeners(tokens):
    from instructor.v2.core.hooks import Hooks

    usage = CompletionUsage(prompt_tokens=tokens, completion_tokens=0, total_tokens=tokens)
    seen = []
    hooks = Hooks()
    hooks.on("completion:usage", lambda data: setattr(data, "total_tokens", -1))
    hooks.on("completion:usage", lambda data: seen.append(data.total_tokens))
    hooks.emit_completion_usage(usage)
    assert seen == [tokens] and usage.total_tokens == tokens


@pytest.mark.parametrize("provider", ["openai", "anthropic", "mistral"])
@given(_count)
def test_batch_usage_is_per_row_and_excluded_from_original_json(provider, tokens):
    from instructor.batch import BatchProcessor, BatchSuccess
    from tests.coverage._batch import Person, blocks, chat

    payload = {"name": "Lee", "age": 30}
    if provider == "anthropic":
        data = blocks(dict(type="tool_use", name="extract_data", input=payload))
        data["result"]["type"] = "succeeded"
        body = data["result"]["message"]
    else:
        data = chat(content=json.dumps(payload))
        body = data["response"]["body"]
    body["usage"] = {"output_tokens": tokens}
    result = BatchProcessor(f"{provider}/local", Person).parse_results(json.dumps(data))[0]
    assert isinstance(result, BatchSuccess) and result.usage == body["usage"]
    plain = BatchSuccess(custom_id=result.custom_id, result=result.result)
    assert plain.usage is None and plain == result
    assert set(type(result).model_fields) == set(result.model_dump()) == {"custom_id", "result", "success"}
    assert not hasattr(result.result, "_raw_response")


async def test_usage_only_events_do_not_become_json_text(asynchronous):
    from instructor.v2.providers.openai.handlers import OpenAIJSONHandler
    from tests.coverage._streams import collect_chunks

    usage = CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    event = ChatCompletionChunk(
        id="usage", created=0, model="example", object="chat.completion.chunk", choices=[], usage=usage
    )
    assert await collect_chunks(OpenAIJSONHandler(), [event], asynchronous) == []


@given(_count)
def test_cache_hit_preserves_historical_usage_without_charging_twice(tokens):
    from instructor.cache import AutoCache, load_cached_response, store_cached_response
    from instructor.v2.core.retry import _finalize_parsed_response
    from tests.coverage._batch import Person

    raw = chat_completion(usage=CompletionUsage(prompt_tokens=tokens, completion_tokens=0, total_tokens=tokens))
    cache = AutoCache()
    model = _finalize_parsed_response(Person(name="Lee", age=30), raw, raw.usage)
    store_cached_response(cache, "row", model)
    restored = load_cached_response(cache, "row", Person)
    assert restored is not None and vars(restored)["_raw_response"].usage.total_tokens == tokens
    assert not hasattr(restored, "_total_usage")
