"""Real SDK requests against loopback HTTP; no provider credentials or mocks."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from importlib import import_module
from typing import Any

import openai
import pytest
from tenacity import AsyncRetrying, Retrying, stop_after_attempt

import instructor
from instructor.core.exceptions import InstructorRetryException
from tests._http_server import QuietHandler, serve
from tests._models import Answer, turn
from tests.coverage._openai import chat_completion
from tests.coverage._streams import resolve


@dataclass
class Reply:
    status: int = 200
    content: str = '{"value":7}'
    stall: bool = False
    retry_after: float = 0.001


class Endpoint:
    def __init__(self, provider: str) -> None:
        self.provider = provider
        self.replies: list[Reply] = []
        self.requests: list[dict[str, Any]] = []
        self.entered = threading.Event()
        self.url = ""


@pytest.fixture(params=["openai", "anthropic"])
def endpoint(request: pytest.FixtureRequest) -> Iterator[Endpoint]:
    if request.param == "anthropic":
        pytest.importorskip("anthropic")
    endpoint = Endpoint(request.param)
    release = threading.Event()

    class Handler(QuietHandler):
        def do_POST(self) -> None:
            body = self.read_json()
            index = len(endpoint.requests)
            endpoint.requests.append(body)
            endpoint.entered.set()
            reply = endpoint.replies[min(index, len(endpoint.replies) - 1)]
            if reply.stall:
                release.wait(timeout=10)
                return
            if reply.status != 200:
                payload = {"error": {"message": "local failure", "type": "api_error"}}
            elif endpoint.provider == "anthropic":
                from anthropic.types import TextBlock, Usage

                from tests.coverage._anthropic import message

                block = TextBlock(type="text", text=reply.content)
                payload = message(block, usage=Usage(input_tokens=0, output_tokens=0)).model_dump(mode="json")
            else:
                payload = chat_completion(content=reply.content).model_dump(mode="json")
            try:
                self.send_json(payload, reply.status, **{"Retry-After": str(reply.retry_after)})
            except (BrokenPipeError, ConnectionResetError):
                pass  # Expected when the client times out or is cancelled.

    with serve(Handler) as url:
        endpoint.url = url + "/v1"
        try:
            yield endpoint
        finally:
            release.set()


def observe(client: Any) -> dict[str, list[Any]]:
    events: dict[str, list[Any]] = {}
    for name in (
        "completion:kwargs",
        "completion:response",
        "completion:error",
        "parse:error",
        "completion:last_attempt",
    ):
        events[name] = []

        client.on(name, lambda *_, event=name, **kw: events[event].append(kw))
    return events


def make_client(endpoint: Endpoint, asynchronous: bool, sdk_retries: int) -> tuple[Any, Any]:
    if endpoint.provider == "anthropic":
        import anthropic

        sdk_type = anthropic.AsyncAnthropic if asynchronous else anthropic.Anthropic
        sdk = sdk_type(api_key="local-only", base_url=endpoint.url, max_retries=sdk_retries)
        return sdk, instructor.from_anthropic(sdk, mode=instructor.Mode.JSON)
    sdk_type = openai.AsyncOpenAI if asynchronous else openai.OpenAI
    sdk = sdk_type(api_key="local-only", base_url=endpoint.url, max_retries=sdk_retries)
    return sdk, instructor.from_openai(sdk, mode=instructor.Mode.JSON)


async def extract(
    endpoint: Endpoint, asynchronous: bool, sdk_retries: int, retries: Any, timeout: Any = None
) -> tuple[Any, dict[str, list[Any]]]:
    sdk, client = make_client(endpoint, asynchronous, sdk_retries)
    events = observe(client)
    try:
        request = client.create(
            model="local",
            max_tokens=32,
            response_model=Answer,
            messages=turn("Extract seven"),
            max_retries=retries,
            # Bound socket waits. A numeric timeout also limits the time available for retries.
            timeout=import_module(endpoint.provider).Timeout(10.0) if timeout is None else timeout,
        )
        return await resolve(request, asynchronous), events
    except InstructorRetryException as exc:
        return exc, events
    finally:
        await resolve(sdk.close(), asynchronous)


@pytest.mark.parametrize(
    "replies,sdk_retries,attempts,http_calls,error_type",
    [
        pytest.param([Reply()], 2, 1, 1, None, id="success"),
        pytest.param([Reply(429), Reply()], 2, 1, 2, None, id="rate-recovery"),
        pytest.param([Reply(500), Reply()], 2, 1, 2, None, id="server-recovery"),
        pytest.param([Reply(429)], 2, 1, 3, openai.RateLimitError, id="sdk-exhaustion"),
        pytest.param([Reply(500)], 0, 1, 1, openai.InternalServerError, id="sdk-disabled"),
        pytest.param([Reply(400)], 2, 1, 1, openai.BadRequestError, id="bad-request"),
        pytest.param([Reply(content="{"), Reply()], 2, 2, 2, None, id="malformed-recovery"),
        pytest.param([Reply(content='{"value":"bad"}')], 2, 3, 3, InstructorRetryException, id="validation-exhaustion"),
        pytest.param([Reply(429), Reply(content="{"), Reply(500), Reply()], 2, 2, 4, None, id="mixed-recovery"),
    ],
)
async def test_http_attempts(
    endpoint: Endpoint,
    asynchronous: bool,
    replies: list[Reply],
    sdk_retries: int,
    attempts: int,
    http_calls: int,
    error_type: Any,
) -> None:
    endpoint.replies = replies
    result, events = await extract(endpoint, asynchronous, sdk_retries, retries=2)
    assert len(endpoint.requests) == http_calls
    assert len(events["completion:kwargs"]) == attempts
    if error_type is None:
        assert result.model_dump() == {"value": 7}
        assert not events["completion:last_attempt"]
    else:
        assert isinstance(result, InstructorRetryException)
        assert result.n_attempts == attempts
        if error_type is not InstructorRetryException:
            assert type(result.__cause__).__name__ == error_type.__name__
            assert len(events["completion:error"]) == 1
        assert events["completion:last_attempt"][0]["attempt_number"] == attempts
    successful_http = sum(replies[min(i, len(replies) - 1)].status == 200 for i in range(http_calls))
    assert len(events["completion:response"]) == successful_http
    assert len(events["parse:error"]) == successful_http - (error_type is None)
    if replies[0].status == 429 and http_calls > 1:
        assert endpoint.requests[0] == endpoint.requests[1]
    if attempts > 1:
        assert len(endpoint.requests[-1]["messages"]) > len(endpoint.requests[0]["messages"])


@pytest.mark.parametrize("exhausted", [False, True], ids=["recovers", "exhausted"])
async def test_custom_policy_can_retry_sdk_exhaustion(endpoint: Endpoint, asynchronous: bool, exhausted: bool) -> None:
    endpoint.replies = [Reply(500), Reply(500), Reply(500) if exhausted else Reply()]
    policy = (AsyncRetrying if asynchronous else Retrying)(stop=stop_after_attempt(2))
    result, events = await extract(endpoint, asynchronous, 1, policy)
    assert len(events["completion:kwargs"]) == 2
    if exhausted:
        assert isinstance(result, InstructorRetryException)
        assert result.n_attempts == 2
        assert len(endpoint.requests) == 4
        assert events["completion:last_attempt"][0]["is_last_attempt"] is True
    else:
        assert result.model_dump() == {"value": 7}
        assert len(endpoint.requests) == 3
        assert not events["completion:last_attempt"]
    assert all(event["is_last_attempt"] is False for event in events["completion:error"])
    assert all(event["max_attempts"] is None for event in events["completion:error"])


@pytest.mark.parametrize("valid", [False, True], ids=["invalid", "valid"])
async def test_numeric_timeout_is_not_a_deadline(
    endpoint: Endpoint, asynchronous: bool, valid: bool, monkeypatch
) -> None:
    # Advance only Instructor's clock when the SDK retries. Keep a real socket timeout.
    monkeypatch.setattr("instructor.v2.core.retry.monotonic", lambda: 2.0 * len(endpoint.requests))
    endpoint.replies = [Reply(429), Reply(content='{"value":7}' if valid else "{")]
    result, events = await extract(endpoint, asynchronous, 1, 3, timeout=2.0)
    assert len(endpoint.requests) == 2
    assert len(events["completion:kwargs"]) == 1
    if valid:
        assert result.model_dump() == {"value": 7}
    else:
        assert isinstance(result, InstructorRetryException)
        assert result.n_attempts == 1
        assert events["completion:last_attempt"][0]["is_last_attempt"] is True


@pytest.mark.parametrize("sdk_retries", [0, 1])
async def test_transport_read_timeout(endpoint: Endpoint, asynchronous: bool, sdk_retries: int) -> None:
    endpoint.replies = [Reply(stall=True)]
    # Only the response is delayed. A busy runner may need longer to connect.
    timeout = import_module(endpoint.provider).Timeout(10.0, read=0.75)
    result, events = await extract(endpoint, asynchronous, sdk_retries, 3, timeout=timeout)
    assert type(result.__cause__).__name__ == "APITimeoutError"
    assert result.n_attempts == 1
    assert len(endpoint.requests) == sdk_retries + 1
    assert not events["completion:response"]


@pytest.mark.parametrize("deadline", [False, True], ids=["cancel", "wait-for"])
async def test_async_cancellation_does_not_retry(endpoint: Endpoint, deadline: bool) -> None:
    endpoint.replies = [Reply(stall=True)]

    sdk, client = make_client(endpoint, True, 2)
    async with sdk:
        events = observe(client)
        task = asyncio.create_task(
            client.create(
                model="local", max_tokens=32, response_model=Answer, messages=turn("Extract seven"), max_retries=3
            )
        )
        assert await asyncio.to_thread(endpoint.entered.wait, 10)
        if deadline:
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(task, timeout=0.02)
        else:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert task.cancelled()
        assert len(endpoint.requests) == 1
        assert len(events["completion:kwargs"]) == 1
        assert not events["completion:error"]
        assert not events["completion:last_attempt"]
