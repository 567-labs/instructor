"""Usage is cumulative for retries, per-row for batches and historical on cache hits."""

import json
from collections import Counter
from typing import Any

import pytest
from hypothesis import given, strategies as st
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.responses import Response, ResponseUsage
from pydantic import BaseModel

from instructor import Provider
from instructor.v2.core.retry import _initialize_usage, _usage_snapshot, _usage_total_tokens
from instructor.v2.core.usage import _accumulate_models, _first_usage, has_compatible_usage, update_total_usage
from instructor.v2.providers.anthropic import usage as messages
from tests.coverage._batch import Person, blocks, chat
from tests.coverage._openai import chat_completion
from tests.v2._answers import sdk_response

_count = st.integers(0, 1_000_000)
_detail = _count | st.booleans() | st.none()
_CHAT = dict(prompt_tokens=1, completion_tokens=2, total_tokens=3)


def add_usage(total: BaseModel, response: Any) -> None:
    record = response.usage
    assert has_compatible_usage(response, total)
    assert update_total_usage(response, total) is response
    assert response.usage is record


def test_openai_subsets_are_not_added_again_to_total() -> None:
    fields = dict(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        prompt_tokens_details=dict(cached_tokens=80, audio_tokens=10),
        completion_tokens_details=dict(reasoning_tokens=30, accepted_prediction_tokens=5, rejected_prediction_tokens=3),
        is_billable=True,
    )
    total = _initialize_usage(Provider.OPENAI)
    for n in (1, 2):
        add_usage(total, chat_completion(usage=CompletionUsage.model_validate(fields)))
        assert _usage_total_tokens(total) == 150 * n
        assert total.prompt_tokens_details.cached_tokens == 80 * n
        assert total.completion_tokens_details.reasoning_tokens == 30 * n
        assert total.model_extra["is_billable"] is True


@pytest.mark.parametrize(
    "record,reply,keys",
    [
        (CompletionUsage, ChatCompletion, ("prompt_tokens", "completion_tokens")),
        (ResponseUsage, Response, ("input_tokens", "output_tokens")),
    ],
    ids=["chat", "responses"],
)
@given(data=st.data())
def test_missing_counts_do_not_erase_previous_usage(record, reply, keys, data):
    """4cd06cda, 422d9f52. Compatible endpoints can omit even SDK-required counters."""
    total = CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    incoming, outgoing = keys
    attempt = st.fixed_dictionaries({}, optional=dict.fromkeys((*keys, "total_tokens"), _count | st.none()))
    cumulative = Counter()
    for fields in data.draw(st.lists(attempt, min_size=1, max_size=8)):
        usage = record.model_construct(**fields)
        known = Counter({k: v for k, v in fields.items() if v is not None})
        minimum = known[incoming] + known[outgoing]
        if {"input_tokens", "output_tokens"} <= known.keys():
            known.setdefault("total_tokens", minimum)
        charged = known.get("total_tokens")
        assert _usage_total_tokens(usage) == charged
        assert _usage_total_tokens(usage, verify=True) == (charged if known["total_tokens"] >= minimum else None)
        cumulative.update(known)
        add_usage(total, reply.model_construct(usage=usage))
        assert total.prompt_tokens == getattr(usage, incoming) == cumulative[incoming]
        assert total.completion_tokens == getattr(usage, outgoing) == cumulative[outgoing]
        assert total.total_tokens == usage.total_tokens == cumulative["total_tokens"]


@given(st.lists(st.tuples(_count, _count, _count, _count, st.booleans()), min_size=1, max_size=16))
def test_openai_responses_api_usage_accumulates_into_chat_total(attempts) -> None:
    """422d9f52. Every prefix has the same counts in the Chat total and latest Responses reply."""
    total = CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    read = written = cached = writes = reasoning = 0
    for prompt, output, cache, think, details in attempts:
        counts = dict(
            input_tokens=prompt + cache, output_tokens=output + think, total_tokens=prompt + cache + output + think
        )
        read += prompt + cache
        written += output + think
        if details:
            counts.update(
                input_tokens_details=dict(cached_tokens=cache, cache_write_tokens=prompt // 2),
                output_tokens_details=dict(reasoning_tokens=think),
            )
            writes += prompt // 2
            cached += cache
            reasoning += think
            usage = ResponseUsage.model_validate(counts)
        else:
            usage = ResponseUsage.model_construct(**counts)
        add_usage(total, Response.model_construct(usage=usage))
        assert usage.input_tokens == total.prompt_tokens == read
        assert usage.output_tokens == total.completion_tokens == written
        assert usage.total_tokens == _usage_total_tokens(total) == read + written
        inputs, outputs = total.prompt_tokens_details, total.completion_tokens_details
        assert inputs is not None
        assert outputs is not None
        assert (inputs.cached_tokens, outputs.reasoning_tokens) == (cached, reasoning)
        if details:
            assert usage.input_tokens_details.cached_tokens == cached
            assert usage.input_tokens_details.cache_write_tokens == inputs.cache_write_tokens == writes
            assert "audio_tokens" not in usage.input_tokens_details.model_dump()
            assert usage.output_tokens_details.reasoning_tokens == reasoning


@given(st.lists(st.tuples(_count, _count, _count, st.booleans()), min_size=1, max_size=12))
def test_anthropic_totals_count_caches_once_and_echo_nested_details(attempts):
    total = messages.initialize_usage()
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
        usage = type(total).model_validate(fields)
        assert messages.update_total_usage(usage, total)
        read += prompt
        written += output
        assert _usage_total_tokens(total) == read + written + 4 * cache
        assert (total.input_tokens, total.output_tokens) == (read, written)
        totals = total.model_dump()
        assert usage.model_dump() == totals
        assert totals["output_tokens_details"]["thinking_tokens"] == written
        assert total.server_tool_use is not None
        assert (total.server_tool_use.web_fetch_requests, total.server_tool_use.web_search_requests) == (n, 2 * n)
        if total.cache_creation:
            assert total.cache_creation.ephemeral_1h_input_tokens == cache
            assert total.cache_creation.ephemeral_5m_input_tokens == 2 * cache
    assert not messages.update_total_usage(usage, object())
    assert not messages.update_total_usage(object(), total)


@given(previous=_detail, current=_detail)
def test_legacy_anthropic_details_only_add_integer_counts(previous, current):
    total = messages.initialize_usage()
    for count, tag in [(previous, "old"), (current, "new")]:
        usage: Any = type(total)(input_tokens=1, output_tokens=2)
        usage.output_tokens_details = {"thinking_tokens": count, "metadata": tag}
        assert messages.update_total_usage(usage, total)
    expected = previous + current if type(previous) is type(current) is int else current
    for value in (total, usage):
        assert (value.input_tokens, value.output_tokens) == (2, 4)
        details = value.output_tokens_details
        assert isinstance(details, dict)
        assert details == {"thinking_tokens": expected, "metadata": "new"}
        assert type(details["thinking_tokens"]) is type(expected)
    assert total.output_tokens_details is not usage.output_tokens_details


@pytest.mark.parametrize("provider,tokens", [(Provider.OPENAI, 12), (Provider.ANTHROPIC, 18)])
def test_supported_usage_keeps_sdk_identity_and_isolates_snapshots(provider, tokens):
    response = sdk_response(provider, [("Value", 7)])
    total = _initialize_usage(provider)
    add_usage(total, response)
    assert _usage_total_tokens(total) == tokens
    snapshot = _usage_snapshot(total)
    assert snapshot.model_dump() == total.model_dump()
    add_usage(total, response.model_copy(deep=True))
    assert _usage_total_tokens(total) == 2 * tokens
    assert _usage_total_tokens(snapshot) == tokens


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
    "provider,fields",
    [
        (Provider.OPENAI, dict(_CHAT, metadata={"nested": []})),
        (Provider.OPENAI, dict(_CHAT, prompt_tokens_details={"other": [1]})),
        (Provider.OPENAI, dict(_CHAT, total_tokens="bad")),
        (Provider.OPENAI, dict(_CHAT, completion_tokens_details="unknown")),
        (Provider.ANTHROPIC, dict(input_tokens=1, output_tokens=2, server_tool_use={"web_search_requests": 3})),
    ],
)
def test_nonstandard_usage_is_handled_by_the_general_accumulator(provider, fields):
    raw = type(_initialize_usage(provider)).model_construct(**fields)
    original = raw.model_copy(deep=True)
    assert _first_usage(raw, messages=provider is Provider.ANTHROPIC) is None
    assert raw == original


def test_extra_metadata_and_upgraded_detail_types_stay_independent():
    class Old(BaseModel, extra="allow"):
        count: int

    detail = Old(count=1)
    raw = CompletionUsage.model_construct(
        prompt_tokens=1, completion_tokens=1, total_tokens=2, prompt_tokens_details=detail
    )
    assert _first_usage(raw) is not None
    assert detail.model_dump() == {"count": 1, "audio_tokens": 0, "cached_tokens": 0}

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


@pytest.mark.parametrize("count", [0, 4])
def test_malformed_counter_does_not_erase_prior_usage(count):
    class Usage(BaseModel):
        count: Any
        details: Any

    total = Usage(count=count, details=Usage(count=3, details=None))
    malformed = Usage(count=False, details="unknown")
    _accumulate_models(malformed, total)
    assert (type(malformed.count), malformed.count) == (int, count)
    assert malformed.details.count == 3
    assert malformed.details is not total.details


@pytest.mark.parametrize("provider", [Provider.GROQ, Provider.ANTHROPIC])
@given(attempts=st.lists(st.tuples(_count, _count), min_size=1, max_size=6))
def test_native_and_beta_usage_accumulates_without_losing_provider_fields(provider, attempts):
    from anthropic.types.beta import BetaMessage, BetaUsage
    from groq.types.chat import ChatCompletion as GroqCompletion
    from groq.types.completion_usage import CompletionUsage as GroqUsage

    total = _initialize_usage(provider)
    charged = 0
    for n, (prompt, output) in enumerate(attempts, 1):
        charged += prompt + output
        if provider == Provider.GROQ:
            record = GroqUsage(
                prompt_tokens=prompt, completion_tokens=output, total_tokens=prompt + output, queue_time=0.5
            )
            add_usage(total, GroqCompletion.model_construct(usage=record))
            assert total.queue_time == n / 2
        else:
            record = BetaUsage(input_tokens=prompt, output_tokens=output, cache_read_input_tokens=1)
            add_usage(total, BetaMessage.model_construct(usage=record))
            charged += 1
        assert _usage_total_tokens(total, verify=True) == _usage_total_tokens(record) == charged


@given(st.lists(st.integers(0, 1000), min_size=2, max_size=8))
def test_upstream_costs_add_without_summing_metadata(charges):
    total = _initialize_usage(Provider.OPENAI)
    details = {"upstream_inference_prompt_cost": 0.125}
    for i, charge in enumerate(charges):
        details.update(upstream_inference_cost=charge / 4, revision=i)
        fields = dict(prompt_tokens=1, completion_tokens=0, total_tokens=1, cost=charge / 4, cost_details=details)
        add_usage(total, chat_completion(usage=CompletionUsage.model_validate(fields)))
        details = {}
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
    assert seen == [usage.total_tokens] == [tokens]


@pytest.mark.parametrize("provider", ["openai", "anthropic", "mistral"])
@given(_count)
def test_batch_usage_is_per_row_and_excluded_from_original_json(provider, tokens):
    from instructor.batch import BatchProcessor, BatchSuccess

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
    assert isinstance(result, BatchSuccess)
    assert result.usage == body["usage"]
    plain = BatchSuccess(custom_id=result.custom_id, result=result.result)
    assert plain.usage is None
    assert plain == result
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

    raw = chat_completion(usage=CompletionUsage(prompt_tokens=tokens, completion_tokens=0, total_tokens=tokens))
    cache = AutoCache()
    model = _finalize_parsed_response(Person(name="Lee", age=30), raw, raw.usage)
    store_cached_response(cache, "row", model)
    restored = load_cached_response(cache, "row", Person)
    assert restored is not None
    assert vars(restored)["_raw_response"].usage.total_tokens == tokens
    assert not hasattr(restored, "_total_usage")
