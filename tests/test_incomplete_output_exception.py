"""
Tests that IncompleteOutputException propagates directly from retry_sync/retry_async
without being wrapped in InstructorRetryException.

Regression tests for issue #2273.
"""

from unittest.mock import AsyncMock, Mock

import openai
import pytest
from pydantic import BaseModel

import instructor
from instructor.core.exceptions import IncompleteOutputException
from instructor.mode import Mode
from tests.openai_http import AsyncClient, Client, MockTransport, Response


class User(BaseModel):
    name: str
    age: int


def _make_truncated_response() -> Mock:
    """Return a mock response that simulates a MAX_TOKENS truncation."""
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message = Mock()
    mock_response.choices[0].message.content = '{"name": "Alice"'  # truncated JSON
    mock_response.choices[0].finish_reason = "length"
    mock_response.usage = None
    return mock_response


def _raise_incomplete(*_args, **_kwargs):
    raise IncompleteOutputException(last_completion=None)


def test_incomplete_output_exception_is_catchable_sync():
    """IncompleteOutputException must be catchable directly, not wrapped."""
    mock_client = Mock()
    mock_client.chat = Mock()
    mock_client.chat.completions = Mock()
    mock_client.chat.completions.create = Mock(side_effect=_raise_incomplete)

    client = instructor.patch(mock_client, mode=Mode.TOOLS)

    with pytest.raises(IncompleteOutputException):
        client.chat.completions.create(  # ty: ignore[no-matching-overload] - runtime-patched API
            model="gpt-4o-mini",
            response_model=User,
            messages=[{"role": "user", "content": "test"}],
            max_retries=0,
        )


def test_incomplete_output_not_wrapped_in_instructor_retry_exception_sync():
    """IncompleteOutputException must NOT be wrapped in InstructorRetryException."""
    mock_client = Mock()
    mock_client.chat = Mock()
    mock_client.chat.completions = Mock()
    mock_client.chat.completions.create = Mock(side_effect=_raise_incomplete)

    client = instructor.patch(mock_client, mode=Mode.TOOLS)

    with pytest.raises(IncompleteOutputException):
        client.chat.completions.create(  # ty: ignore[no-matching-overload] - runtime-patched API
            model="gpt-4o-mini",
            response_model=User,
            messages=[{"role": "user", "content": "test"}],
            max_retries=3,
        )


def test_incomplete_output_exception_with_max_retries_zero():
    """IncompleteOutputException is raised immediately when max_retries=0."""
    call_count = {"n": 0}

    def _raise_incomplete_and_count(*_args, **_kwargs):
        call_count["n"] += 1
        raise IncompleteOutputException(last_completion=None)

    mock_client = Mock()
    mock_client.chat = Mock()
    mock_client.chat.completions = Mock()
    mock_client.chat.completions.create = _raise_incomplete_and_count

    client = instructor.patch(mock_client, mode=Mode.TOOLS)

    with pytest.raises(IncompleteOutputException):
        client.chat.completions.create(  # ty: ignore[no-matching-overload] - runtime-patched API
            model="gpt-4o-mini",
            response_model=User,
            messages=[{"role": "user", "content": "test"}],
            max_retries=0,
        )

    # Should only have been called once (no retries for IncompleteOutputException)
    assert call_count["n"] == 1


@pytest.mark.asyncio
async def test_incomplete_output_exception_is_catchable_async():
    """Async path: IncompleteOutputException must be directly catchable."""
    mock_client = Mock()
    mock_client.chat = Mock()
    mock_client.chat.completions = Mock()
    mock_client.chat.completions.create = AsyncMock(side_effect=_raise_incomplete)

    client = instructor.patch(mock_client, mode=Mode.TOOLS)

    with pytest.raises(IncompleteOutputException):
        await client.chat.completions.create(  # ty: ignore[no-matching-overload] - runtime-patched API
            model="gpt-4o-mini",
            response_model=User,
            messages=[{"role": "user", "content": "test"}],
            max_retries=0,
        )


def _truncated_tool_response() -> Response:
    return Response(
        200,
        json={
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "length",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c",
                                "type": "function",
                                "function": {"name": "User", "arguments": '{"na'},
                            }
                        ],
                    },
                }
            ],
        },
    )


def _record_error_hooks(client: instructor.Instructor | instructor.AsyncInstructor):
    seen: list[tuple[str, type[Exception], dict[str, object]]] = []
    for name in ("completion:error", "parse:error", "completion:last_attempt"):
        client.on(
            name,
            lambda e, _n=name, **kw: seen.append((_n, type(e), kw)),
        )
    return seen


def test_incomplete_output_emits_error_hooks_sync():
    transport = MockTransport(lambda _req: _truncated_tool_response())
    client = instructor.from_openai(
        openai.OpenAI(api_key="k", http_client=Client(transport=transport))
    )
    seen = _record_error_hooks(client)

    with pytest.raises(IncompleteOutputException):
        client.create(
            model="m",
            response_model=User,
            messages=[{"role": "user", "content": "x"}],
            max_retries=2,
        )

    expected_meta = {"attempt_number": 1, "max_attempts": 3, "is_last_attempt": True}
    assert seen == [
        ("completion:error", IncompleteOutputException, expected_meta),
        ("completion:last_attempt", IncompleteOutputException, expected_meta),
    ]


@pytest.mark.asyncio
async def test_incomplete_output_emits_error_hooks_async():
    transport = MockTransport(lambda _req: _truncated_tool_response())
    client = instructor.from_openai(
        openai.AsyncOpenAI(api_key="k", http_client=AsyncClient(transport=transport))
    )
    seen = _record_error_hooks(client)

    with pytest.raises(IncompleteOutputException):
        await client.create(
            model="m",
            response_model=User,
            messages=[{"role": "user", "content": "x"}],
            max_retries=2,
        )

    expected_meta = {"attempt_number": 1, "max_attempts": 3, "is_last_attempt": True}
    assert seen == [
        ("completion:error", IncompleteOutputException, expected_meta),
        ("completion:last_attempt", IncompleteOutputException, expected_meta),
    ]
