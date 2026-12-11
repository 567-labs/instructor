"""Run the same observable retry contracts through both public entry points."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Generator
from typing import Any
from unittest import TestCase
from unittest.mock import Mock, call, patch

import pytest
from hypothesis import example, given, strategies as st
from pydantic import ValidationError
from tenacity import AsyncRetrying, AttemptManager, RetryError, Retrying, retry_if_exception_type, stop_after_attempt

from instructor import Mode, Partial, Provider
from instructor.v2.core import retry
from instructor.v2.core.errors import IncompleteOutputException, InstructorRetryException, ResponseParsingError
from instructor.v2.core.hooks import HookName, Hooks
from instructor.v2.dsl.response_list import ListResponse
from tests.v2._answers import Value as Answer


def invalid(n: int = 0) -> ValidationError:
    with pytest.raises(ValidationError) as exc:
        Answer.model_validate({"value": f"bad-{n}"})
    return exc.value


def metadata(n: int, limit: int | None, last: bool) -> dict[str, Any]:
    return {"attempt_number": n, "max_attempts": limit, "is_last_attempt": last}


def turn(text: str) -> dict[str, str]:
    return {"role": "user", "content": text}


class Trial:
    """Control the transport and parser, retaining the real policies and hooks."""

    def __init__(self, asynchronous: bool):
        self.asynchronous = asynchronous
        self.policy = AsyncRetrying if asynchronous else Retrying
        self.send = Mock()
        self.parse = Mock(return_value=Answer(value=42))
        self.reask = Mock(side_effect=self.correct)
        self.update = Mock()
        self.usage = {"tokens": 7}
        self.messages = [turn("first")]
        self.hooks = Hooks()
        self.events = {name: Mock() for name in HookName}
        for name, spy in self.events.items():
            self.hooks.on(name, spy)

    def correct(self, kwargs: dict[str, Any], **_):
        return {**kwargs, "messages": [*kwargs["messages"], turn(f"retry-{self.parse.call_count}")]}

    async def async_send(self, *args: Any, **kw: Any) -> Any:
        return self.send(*args, **kw)

    async def run(self, retries: Any = 1, *, model: type[Answer] | None = Answer, **options: Any) -> Any:
        request = {"messages": self.messages, **options}
        parsers = Mock(response_parser=self.parse, reask_handler=self.reask)
        args = (model, Provider.OPENAI, Mode.JSON, {"language": "en"}, retries, ("prefix",), request, False, self.hooks)
        with (
            patch.object(retry.mode_registry, "get_handlers", return_value=parsers),
            patch.object(retry, "_initialize_usage", return_value=self.usage),
            patch.object(retry, "update_total_usage", self.update),
        ):
            if self.asynchronous:
                return await retry.retry_async_v2(self.async_send, *args)
            return retry.retry_sync_v2(self.send, *args)


@pytest.fixture(params=[False, True], ids=["sync", "async"])
def trial(request: pytest.FixtureRequest, caplog: pytest.LogCaptureFixture) -> Trial:
    caplog.set_level(logging.DEBUG, logger="instructor.v2.retry")
    return Trial(request.param)


def test_initialization_and_list_result() -> None:
    from openai.types import CompletionUsage

    usage = retry._initialize_usage(Provider.OPENAI)
    assert isinstance(usage, CompletionUsage) and retry._initialize_usage(Mode.TOOLS) == usage
    assert usage.prompt_tokens == usage.completion_tokens == usage.total_tokens == 0
    raw = object()
    result = retry._finalize_parsed_response([1, 2], raw)
    assert isinstance(result, ListResponse) and result == [1, 2]
    assert result._raw_response is raw


@pytest.mark.parametrize("stream,partial", [(True, True), (True, False), (False, True)])
async def test_only_a_sync_partial_stream_prefetches_and_owns_the_iterator(trial, stream, partial):
    source = (n for n in range(3))
    trial.parse.return_value = source
    result = await trial.run(model=Partial[Answer] if partial else Answer, stream=stream)
    if stream and partial and not trial.asynchronous:
        assert result is not source and next(result) == 0
        result.close()
        assert list(source) == []
    else:
        assert result is source and list(source) == [0, 1, 2]


async def test_unstructured_calls_skip_the_parser(trial: Trial) -> None:
    raw = object()
    trial.send.return_value = raw
    assert await trial.run(model=None, extra=1) is raw
    trial.send.assert_called_once_with("prefix", messages=trial.messages, extra=1)
    trial.parse.assert_not_called()


@pytest.mark.parametrize("stream", [None, False, True])
async def test_parser_receives_context_flags_and_original_response(
    trial: Trial, stream: bool | None, caplog: pytest.LogCaptureFixture
) -> None:
    raw = object()
    trial.send.return_value = raw
    result = await trial.run() if stream is None else await trial.run(stream=stream)
    assert result.value == 42 and result._raw_response is raw
    assert trial.send.call_args.kwargs["messages"][0] is not trial.messages[0]
    assert getattr(result, "_total_usage", None) is None
    trial.parse.assert_called_once_with(
        response=raw,
        response_model=Answer,
        validation_context={"language": "en"},
        strict=False,
        stream=bool(stream),
        is_async=trial.asynchronous,
    )
    trial.events[HookName.COMPLETION_RESPONSE].assert_called_once_with(raw)
    trial.update.assert_called_once_with(response=raw, total_usage=trial.usage)
    assert "Successfully parsed response on attempt 1" in caplog.messages


@pytest.mark.parametrize("error", [invalid(), json.JSONDecodeError("bad", "", 0), ResponseParsingError("missing")])
async def test_parse_errors_trigger_one_correction(trial: Trial, error: Exception) -> None:
    raw = [object(), object()]
    trial.send.side_effect = raw
    trial.parse.side_effect = [error, Answer(value=7)]
    assert (await trial.run()).value == 7
    trial.reask.assert_called_once_with(kwargs={"messages": [turn("first")]}, response=raw[0], exception=error)
    assert trial.messages == [turn("first")]
    assert trial.send.call_args.kwargs["messages"] == [turn("first"), turn("retry-1")]
    assert trial.events[HookName.COMPLETION_KWARGS].call_count == 2
    assert trial.events[HookName.COMPLETION_RESPONSE].call_args_list == [call(r) for r in raw]
    trial.events[HookName.PARSE_ERROR].assert_called_once_with(error, **metadata(1, 2, False))
    trial.events[HookName.COMPLETION_ERROR].assert_not_called()
    trial.events[HookName.COMPLETION_LAST_ATTEMPT].assert_not_called()


@pytest.mark.parametrize("retries,timeout", [(0, None), (3, 0), (-1, None)])
async def test_expired_policy_still_makes_the_first_attempt(
    trial: Trial, retries: int, timeout: int | None, caplog: pytest.LogCaptureFixture
) -> None:
    trial.parse.side_effect = invalid()
    trial.send.return_value = object()
    with patch.object(retry, "monotonic", return_value=42), pytest.raises(InstructorRetryException) as exc:
        await trial.run(retries, timeout=timeout)
    assert trial.send.call_count == exc.value.n_attempts == 1
    assert exc.value.last_completion is trial.send.return_value
    assert "Validation error on attempt 1" in caplog.text
    assert "Max retries exceeded. Total attempts: 1" in caplog.text


@given(st.booleans(), st.integers(0, 3), st.sampled_from(["plain", "reraise", "wrap", "callback"]))
async def test_transport_exhaustion_keeps_the_cause_and_emits_one_final_hook(asynchronous, previous, policy):
    """3b0c2227, 3d8d4495, 59be5f7b, babd8e9f. A policy can stop before any completion, even by callback."""
    trial = Trial(asynchronous)
    failure = OSError("connection failed")
    raw = [object() for _ in range(previous)]
    trial.send.side_effect = [*raw, failure]
    trial.parse.side_effect = invalid()
    n = previous + 1
    custom = trial.policy(
        stop=stop_after_attempt(n),
        reraise=policy == "reraise",
        retry_error_callback=(lambda _: None) if policy == "callback" else None,
    )
    limit = n + 2 if policy == "plain" else None
    with pytest.raises(InstructorRetryException) as caught:
        await trial.run(n + 1 if limit else custom)
    error = caught.value
    assert trial.send.call_count == error.n_attempts == n
    assert error.last_completion is (raw[-1] if raw else None)
    assert len(error.failed_attempts or ()) == previous
    cause = error.__cause__
    if policy == "wrap":
        assert isinstance(cause, RetryError) and cause.last_attempt.exception() is failure
    else:
        assert cause is failure and error.args[0] == str(failure)
    trial.events[HookName.COMPLETION_ERROR].assert_called_once_with(failure, **metadata(n, limit, bool(limit)))
    trial.events[HookName.COMPLETION_LAST_ATTEMPT].assert_called_once_with(cause, **metadata(n, limit, True))


async def test_sdk_validation_failures_have_no_completion(trial: Trial, caplog: pytest.LogCaptureFixture) -> None:
    errors = [invalid(1), invalid(2)]
    trial.send.side_effect = errors
    with pytest.raises(InstructorRetryException) as caught:
        await trial.run()
    assert caught.value.n_attempts == 2 and caught.value.failed_attempts == []
    hooks = trial.events
    calls = [call(exc, **metadata(i, 2, i == 2)) for i, exc in enumerate(errors, 1)]
    assert hooks[HookName.COMPLETION_ERROR].call_args_list == calls
    assert hooks[HookName.COMPLETION_LAST_ATTEMPT].call_args_list == calls[-1:]
    for i in (1, 2):
        assert f"API call failed on attempt {i} (ValidationError)" in caplog.messages
        assert f"bad-{i}" not in caplog.text


@given(st.booleans(), st.integers(1, 5), st.booleans())
@example(False, 1, False)
@example(True, 3, True)
async def test_exhaustion_retains_every_attempt(asynchronous: bool, n: int, callback: bool) -> None:
    """71765b13, 9eebba28, 3c01abce, e8731bc6, 9c0c867c, dc786a9c. Retain attempts and log failures safely."""
    trial = Trial(asynchronous)
    responses = [object() for _ in range(n)]
    errors = [invalid(i) for i in range(n)]
    trial.send.side_effect = responses
    trial.parse.side_effect = errors
    policy = trial.policy(stop=stop_after_attempt(n), retry_error_callback=lambda _: None) if callback else n - 1
    with TestCase().assertLogs(retry.logger, logging.DEBUG) as logs, pytest.raises(InstructorRetryException) as caught:
        await trial.run(policy)
    [failure] = (r for r in logs.records if r.levelno == logging.ERROR)
    assert failure.getMessage() == f"Max retries exceeded. Total attempts: {n} (ValidationError)"
    assert all("bad-" not in line for line in logs.output)
    assert [r.getMessage() for r in logs.records if r.levelno == logging.DEBUG] == [
        f"Validation error on attempt {i} (ValidationError)" for i in range(1, n + 1)
    ]
    error = caught.value
    assert error.args[0] == str(errors[-1])
    assert error.n_attempts == trial.parse.call_count == trial.send.call_count == n
    assert error.last_completion is responses[-1] and error.total_usage is trial.usage
    assert error.messages == [turn("first"), *(turn(f"retry-{i}") for i in range(1, n + 1))]
    assert error.create_kwargs == {"messages": error.messages}
    attempts = error.failed_attempts
    assert attempts is not None and len(attempts) == n
    assert trial.update.call_args_list == [call(response=r, total_usage=trial.usage) for r in responses]
    assert trial.events[HookName.COMPLETION_RESPONSE].call_args_list == [call(r) for r in responses]
    calls = []
    for i, attempt in enumerate(attempts, 1):
        assert attempt.attempt_number == i
        assert attempt.completion is responses[i - 1]
        assert attempt.exception is errors[i - 1]
        assert trial.reask.call_args_list[i - 1].kwargs["exception"] is attempt.exception
        calls.append(call(attempt.exception, **metadata(i, None if callback else n, i == n and not callback)))
    assert trial.events[HookName.PARSE_ERROR].call_args_list == calls
    trial.events[HookName.COMPLETION_ERROR].assert_not_called()
    trial.events[HookName.COMPLETION_LAST_ATTEMPT].assert_called_once_with(
        errors[-1], **metadata(n, None if callback else n, True)
    )


@pytest.mark.parametrize("stage", ["send", "parse"])
@pytest.mark.parametrize("custom", [True, False])
@pytest.mark.parametrize("fault", [IncompleteOutputException, asyncio.CancelledError])
async def test_truncation_and_cancellation_are_terminal(trial: Trial, stage: str, custom: bool, fault):
    error = fault()
    getattr(trial, stage).side_effect = error
    policy = trial.policy(stop=stop_after_attempt(3), retry=retry_if_exception_type(BaseException))
    with pytest.raises(fault) as caught:
        await trial.run(policy if custom else 3)
    assert caught.value is error
    assert trial.send.call_count == 1
    trial.reask.assert_not_called()
    trial.events[HookName.COMPLETION_ERROR].assert_not_called()


class EmptyPolicy(Retrying):
    def __iter__(self) -> Generator[AttemptManager, None, None]:
        yield from ()


class EmptyAsyncPolicy(AsyncRetrying):
    async def __anext__(self) -> Any:
        raise StopAsyncIteration


async def test_empty_policy_preserves_request(trial: Trial, caplog: pytest.LogCaptureFixture) -> None:
    with pytest.raises(InstructorRetryException) as caught:
        await trial.run(EmptyAsyncPolicy() if trial.asynchronous else EmptyPolicy())
    error = caught.value
    assert error.args[0] == "Unknown error" and error.n_attempts == 0 and error.last_completion is None
    assert error.failed_attempts == [] and error.total_usage is trial.usage
    assert error.messages == trial.messages and error.create_kwargs == {"messages": trial.messages}
    entry = "async" if trial.asynchronous else "sync"
    assert f"Unexpected code path in retry_{entry}_v2" in caplog.messages
    trial.send.assert_not_called()


@given(st.integers(-3, 8), st.integers(0, 10), st.booleans(), st.booleans())
async def test_default_attempts_stop_at_success_limit_or_deadline(retries, failures, expired, asynchronous):
    trial = Trial(asynchronous)
    trial.parse.side_effect = [invalid()] * failures + [Answer(value=42)]
    limit = max(retries, 0) + 1
    attempts = min(failures + 1, 1 if expired else limit)
    timeout = 0 if expired else None
    if attempts > failures:
        assert (await trial.run(retries, timeout=timeout)).value == 42
    else:
        with pytest.raises(InstructorRetryException) as caught:
            await trial.run(retries, timeout=timeout)
        assert caught.value.n_attempts == attempts
        assert trial.events[HookName.PARSE_ERROR].call_args.kwargs == metadata(attempts, limit, True)
    assert trial.send.call_count == attempts


async def test_default_schedule_yields_to_the_event_loop_between_attempts(monkeypatch):
    sleep = asyncio.sleep

    async def checkpoint(delay):
        assert delay == 0
        await sleep(delay)

    monkeypatch.setattr(asyncio, "sleep", checkpoint)
    completed = []
    async for index in retry._schedule(range(3)):
        assert len(completed) == index
        asyncio.get_running_loop().call_soon(completed.append, index)
    assert completed == [0, 1, 2]
