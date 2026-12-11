"""A failed extraction may only spend another attempt below its cumulative budget."""

import sys
from itertools import accumulate, takewhile
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from hypothesis import given, settings, strategies as st
from openai.types.responses import ResponseUsage
from tenacity import AsyncRetrying, Retrying, stop_after_attempt

from instructor import AsyncInstructor, Instructor, Mode, Provider
from instructor.v2.core import budget, retry, usage
from instructor.v2.core.client import AsyncResponse, Response
from instructor.v2.core.errors import InstructorRetryException, TokenBudgetExceeded, TokenUsageUnavailableError
from instructor.v2.core.hooks import Hooks
from instructor.v2.core.patch import patch_v2
from instructor.v2.dsl.response_list import ListResponse
from tests.coverage._openai import function_response, value_reply
from tests.coverage._streams import resolve
from tests.v2._answers import Value

MESSAGES = [{"role": "user", "content": "extract"}]


def test_legacy_helpers_refer_to_the_shared_policies():
    assert retry._budget_error is budget._budget_error
    assert retry._validate_token_budget is budget._validate_token_budget
    assert retry._usage_snapshot is usage._usage_snapshot
    assert retry._usage_total_tokens is usage._usage_total_tokens


def surfaces(send, asynchronous):
    client = (AsyncInstructor if asynchronous else Instructor)(None, send)
    return client, AsyncResponse(client) if isinstance(client, AsyncInstructor) else Response(client)


async def run(send, limit, *, model=Value, mode=Mode.JSON, retries=3, hooks=None, **options):
    remote = isinstance(send, AsyncMock)
    create = retry.retry_async if remote else retry.retry_sync
    request = {"messages": MESSAGES, **options}
    pending = create(send, model, (), request, mode=mode, max_retries=retries, hooks=hooks, token_budget=limit)
    return await resolve(pending, remote)


@pytest.mark.parametrize("custom", [True, False])
@pytest.mark.parametrize("with_hooks", [True, False])
async def test_budget_stop_is_terminal_even_for_custom_policies(asynchronous, custom, with_hooks):
    response = value_reply("invalid", tokens=100)
    send = (AsyncMock if asynchronous else Mock)(return_value=response)
    measured, failed, terminal = Mock(), Mock(), Mock()
    hooks = Hooks()
    hooks.on("completion:usage", measured)
    hooks.on("parse:error", failed)
    hooks.on("completion:last_attempt", terminal)
    policy = AsyncRetrying if asynchronous else Retrying
    retries = policy(stop=stop_after_attempt(4)) if custom else 3
    handlers = retry.mode_registry.get_handlers(Provider.OPENAI, Mode.JSON)
    with patch.object(handlers, "reask_handler") as reask, pytest.raises(TokenBudgetExceeded) as caught:
        await run(send, 100, retries=retries, hooks=hooks if with_hooks else None)
    error = caught.value
    assert isinstance(error, InstructorRetryException)
    assert error.budget == error.total_usage.total_tokens == 100
    assert error.n_attempts == send.call_count == 1
    assert error.last_completion is response
    assert error.messages == MESSAGES and error.create_kwargs == {"messages": MESSAGES}
    assert error.failed_attempts and [f.completion for f in error.failed_attempts] == [response]
    reask.assert_not_called()
    if with_hooks:
        measured.assert_called_once_with(error.total_usage, attempt_number=1)
        info = {"attempt_number": 1, "max_attempts": None if custom else 4, "is_last_attempt": True}
        failed.assert_called_once_with(error.__cause__, **info)
        terminal.assert_called_once_with(error, **info)


@settings(max_examples=16)
@given(limit=st.integers(1, 50), excess=st.integers(0, 50))
async def test_valid_result_crossing_the_budget_keeps_independent_usage_snapshots(asynchronous, limit, excess):
    charges = [value_reply("invalid", tokens=limit - 1), value_reply(7, tokens=1 + excess)]
    send = (AsyncMock if asynchronous else Mock)(side_effect=charges)
    hooks = Hooks()
    events = []
    hooks.on("completion:usage", lambda current, attempt_number: events.append((current, attempt_number)))
    result = await run(send, limit, hooks=hooks)
    assert result == Value(value=7)
    assert send.call_count == 2
    assert [(u.total_tokens, n) for u, n in events] == [(limit - 1, 1), (limit + excess, 2)]
    assert events[0][0] is not events[1][0]
    assert result._total_usage.total_tokens == limit + excess


@settings(max_examples=16)
@given(limit=st.integers(1, 1000), known=st.booleans())
async def test_missing_responses_total_cannot_bypass_budget(asynchronous, limit, known):
    response = function_response("test", "Value", '{"value":"invalid"}')
    response.usage = ResponseUsage.model_construct(input_tokens=limit, output_tokens=0 if known else None)
    send = (AsyncMock if asynchronous else Mock)(return_value=response)
    with pytest.raises(TokenBudgetExceeded if known else TokenUsageUnavailableError):
        await run(send, limit, mode=Mode.RESPONSES_TOOLS)
    assert send.call_count == 1


@settings(max_examples=12)
@given(used=st.integers(1, 1000), excess=st.integers(0, 100))
async def test_underreported_total_cannot_authorize_another_attempt(asynchronous, used, excess):
    for mode in (Mode.JSON, Mode.RESPONSES_TOOLS):
        response = value_reply("invalid", tokens=used + excess)
        if mode is Mode.RESPONSES_TOOLS:
            response = function_response("test", "Value", '{"value":"invalid"}')
            response.usage = ResponseUsage.model_construct(input_tokens=used, output_tokens=excess)
        assert response.usage is not None
        response.usage.total_tokens = used - 1
        send = (AsyncMock if asynchronous else Mock)(return_value=response)
        with pytest.raises(TokenUsageUnavailableError):
            await run(send, used, mode=mode)
        send.assert_called_once()


@pytest.mark.parametrize("tokens", [None, -1, -100])
async def test_untrusted_usage_never_authorizes_a_retry(asynchronous, tokens):
    send = (AsyncMock if asynchronous else Mock)(return_value=value_reply("invalid", tokens=tokens))
    handlers = retry.mode_registry.get_handlers(Provider.OPENAI, Mode.JSON)
    with patch.object(handlers, "reask_handler") as reask, pytest.raises(TokenUsageUnavailableError) as caught:
        await run(send, 100)
    assert caught.value.n_attempts == send.call_count == 1
    reask.assert_not_called()


@pytest.mark.parametrize(
    "limit,model,stream,exception",
    [
        (0, Value, False, ValueError),
        (-1, Value, False, ValueError),
        (True, Value, False, TypeError),
        (1.5, Value, False, TypeError),
        (100, None, False, ValueError),
        (100, Value, True, ValueError),
    ],
)
async def test_invalid_configuration_is_rejected_before_io(asynchronous, limit, model, stream, exception):
    send = AsyncMock() if asynchronous else Mock()
    create = patch_v2(send, Provider.OPENAI, Mode.JSON)
    with pytest.raises(exception):
        await run(send, limit, model=model, stream=stream)
    with pytest.raises(exception):
        await resolve(create(model, token_budget=limit, stream=stream), asynchronous)
    for api in surfaces(create, asynchronous):
        with pytest.raises(exception):
            await resolve(
                api.create(response_model=model, messages=[], token_budget=limit, stream=stream), asynchronous
            )
    send.assert_not_called()


@pytest.mark.parametrize("provider", [Provider.ANTHROPIC, Provider.OPENAI])
def test_one_complete_usage_record_needs_no_empty_sdk_accumulator(provider):
    from tests.coverage._anthropic import message, tool

    if provider is Provider.ANTHROPIC:
        reply, mode = message(tool("Value", {"value": 7})), Mode.TOOLS
    else:
        reply, mode = value_reply(7, tokens=18), Mode.JSON
    create = patch_v2(lambda **_: reply, provider, mode)
    with patch.object(retry, "_initialize_usage") as initialize:
        result = create(Value, messages=MESSAGES)
    initialize.assert_not_called()
    total = vars(result)["_total_usage"]
    assert total is not reply.usage and usage._usage_total_tokens(total) == 18


@settings(max_examples=20)
@given(charges=st.lists(st.none() | st.integers(0, 1000), min_size=1, max_size=6))
async def test_only_a_complete_prefix_of_attempts_has_a_known_total(asynchronous, charges):
    attempts = [value_reply(7 if i == len(charges) else "bad", tokens=n) for i, n in enumerate(charges, 1)]
    send = (AsyncMock if asynchronous else Mock)(side_effect=attempts)
    create = patch_v2(send, Provider.OPENAI, Mode.JSON)
    totals = []
    hooks = Hooks()
    hooks.on("completion:usage", lambda usage: totals.append(usage.total_tokens))
    result = await resolve(create(Value, messages=MESSAGES, max_retries=len(charges) - 1, hooks=hooks), asynchronous)
    assert totals == list(accumulate(takewhile(lambda n: n is not None, charges)))
    usage = getattr(result, "_total_usage", None)
    if None in charges:
        assert usage is None
    else:
        assert usage is not None and usage.total_tokens == sum(charges)
    assert result.value == 7 and send.call_count == len(charges)


@settings(max_examples=24)
@given(charge=st.integers(1, 10_000), change=st.sampled_from(["before", "after", "reduce", "unchanged"]))
async def test_response_hooks_cannot_authorize_spending_with_altered_counts(asynchronous, charge, change):
    reply = value_reply("bad", tokens=charge)
    assert reply.usage is not None
    if change == "before":
        reply.usage.prompt_tokens = 1  # Components exceed the reported total.
    send = (AsyncMock if asynchronous else Mock)(return_value=reply)
    events = []

    class Observer(Hooks):
        def emit_completion_response(self, response):
            events.append("response")
            response.usage = value_reply(0, tokens=0 if change == "reduce" else charge).usage
            assert response.usage is not None
            response.usage.prompt_tokens = int(change == "after")

        def emit_completion_usage(self, usage, **kwargs):
            events.append((usage.total_tokens, kwargs["attempt_number"]))
            usage.completion_tokens = usage.total_tokens = 0

    verified = change == "unchanged"
    with pytest.raises(TokenBudgetExceeded if verified else TokenUsageUnavailableError):
        await run(send, charge, hooks=Observer())
    assert events == (["response", (charge, 1)] if verified else ["response"])
    send.assert_called_once()


@given(st.booleans(), st.integers(1, 1000))
async def test_the_prepared_request_and_its_parser_stay_together(asynchronous, stream, limit):
    """An extension can change the wire format but cannot bypass a spending limit."""
    from dataclasses import replace

    send = (AsyncMock if asynchronous else Mock)(return_value=value_reply(1, tokens=1))
    handlers = replace(
        retry.mode_registry.get_handlers(Provider.OPENAI, Mode.JSON),
        request_handler=lambda response_model, kwargs: (response_model, dict(kwargs, stream=stream)),
        response_parser=lambda **_: Value(value=2),
    )
    create = patch_v2(send, Provider.OPENAI, Mode.JSON)
    with patch.object(retry.mode_registry, "get_handlers", side_effect=[handlers]):
        if stream:
            with pytest.raises(ValueError, match="streaming"):
                await resolve(create(Value, token_budget=limit), asynchronous)
            send.assert_not_called()
        else:
            assert (await resolve(create(Value, token_budget=limit), asynchronous)).value == 2


async def test_both_client_surfaces_forward_budgets(asynchronous):
    send = (AsyncMock if asynchronous else Mock)(return_value=Value(value=1))
    for limit, api in enumerate(surfaces(send, asynchronous), start=10):
        result = await resolve(api.create(response_model=Value, messages=[], token_budget=limit), asynchronous)
        assert result.value == 1 and send.call_args.kwargs["token_budget"] == limit


@pytest.mark.parametrize("existing", [False, True])
def test_list_results_and_slices_retain_a_snapshot(existing):
    raw = value_reply(1, tokens=100)
    items = [Value(value=1), Value(value=2)]
    source = ListResponse(items) if existing else items
    result = retry._finalize_parsed_response(source, raw, total_usage=raw.usage)
    assert isinstance(result, ListResponse) and (result is source) == existing
    assert result.get_total_usage() is not raw.usage
    assert raw.usage is not None
    raw.usage.total_tokens = 7
    for view in (result, result[:1]):
        assert view[0] == Value(value=1)
        assert view.get_raw_response() is raw and view.get_total_usage().total_tokens == 100
    assert retry._finalize_parsed_response("plain", raw) == "plain"


@given(st.lists(st.integers(0, 10**8), min_size=4, max_size=4))
def test_anthropic_cache_tokens_count_toward_the_budget(parts):
    """5fb0dce2. Optional cache counters contribute to total usage."""
    received = SimpleNamespace(input_tokens=parts[0], output_tokens=parts[1])
    assert usage._usage_total_tokens(received) == sum(parts[:2])
    received.cache_creation_input_tokens, received.cache_read_input_tokens = parts[2:]
    assert usage._usage_total_tokens(received) == sum(parts)


@given(st.booleans() | st.floats() | st.integers(max_value=-1) | st.text())
def test_malformed_usage_cannot_reduce_the_budget_total(value: Any):
    for current in (SimpleNamespace(total_tokens=value), SimpleNamespace(input_tokens=2, output_tokens=value)):
        assert usage._usage_total_tokens(current) is None


def test_unknown_usage_is_snapshotted_without_an_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic.types.usage", None)
    current = SimpleNamespace(label="unavailable")
    assert not usage.has_compatible_usage(object(), current)
    args = (True, current, 1, object(), {}, [])
    assert budget._budget_error(None, *args) is None
    error = budget._budget_error(100, *args)
    assert isinstance(error, TokenUsageUnavailableError)
    assert error.total_usage is not current and error.total_usage == current
