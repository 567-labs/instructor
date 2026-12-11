from __future__ import annotations

import json
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import pytest
from hypothesis import given, strategies as st
from openai.types.chat import ChatCompletion
from openai.types.completion_usage import CompletionUsage
from pydantic import BaseModel, PrivateAttr, ValidationError

from instructor.core import retry_async, retry_sync
from instructor.processing import handle_reask_kwargs
from instructor.v2.core.errors import InstructorRetryException
from instructor.v2.core.messages import isolate_retry_kwargs
from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from tests import openai_http as httpx
from tests._http_server import QuietHandler, serve
from tests.coverage._openai import chat_completion, tool_call
from tests.coverage._streams import resolve


class Answer(BaseModel):
    name: str
    age: int
    _total_usage: CompletionUsage = PrivateAttr()


def _completion(call_id: str, *, valid: bool) -> ChatCompletion:
    answer = {"name": "Ada", "age": 37} if valid else {"name": "Ada"}
    usage = CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    return chat_completion(tool_calls=[tool_call("Answer", answer, call_id)], usage=usage)


@dataclass
class RetryEndpoint:
    url: str = ""
    responses: list[ChatCompletion] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)


@pytest.fixture
def retry_endpoint() -> Iterator[RetryEndpoint]:
    endpoint = RetryEndpoint()

    class Handler(QuietHandler):
        def do_POST(self) -> None:
            endpoint.calls.append({"path": self.path, "body": self.read_json()})
            if not endpoint.responses:
                self.send_error(500, "No response queued for this request")
                return
            self.send_json(endpoint.responses.pop(0).model_dump(mode="json"))

    with serve(Handler) as url:
        endpoint.url = url + "/v1"
        yield endpoint


@pytest.mark.parametrize("succeeds", [False, True], ids=["exhausted", "recovered"])
async def test_public_retries_isolate_reused_caller_history_over_http(
    retry_endpoint: RetryEndpoint, asynchronous: bool, succeeds: bool
) -> None:
    retry_endpoint.responses = [
        _completion(f"call_{index}", valid=succeeds and index % 2 == 0) for index in range(1, 5)
    ]
    messages = [
        {"role": "system", "content": "Extract the person."},
        {"role": "user", "content": [{"type": "text", "text": "Ada is 37 years old."}]},
    ]
    kwargs: dict[str, Any] = {
        "model": "local",
        "messages": messages,
        "tools": [{"type": "function", "function": {"name": "Answer", "parameters": Answer.model_json_schema()}}],
    }
    snapshot = deepcopy(kwargs)
    failures = []
    async with httpx.connected(retry_endpoint.url, asynchronous) as client:
        retry = retry_async if asynchronous else retry_sync

        async def run():
            return await resolve(retry(client.chat.completions.create, Answer, (), kwargs, max_retries=1), asynchronous)

        for _ in range(2):
            if succeeds:
                result = await run()
                assert isinstance(result, Answer)
                assert result.model_dump() == {"name": "Ada", "age": 37}
                assert result._total_usage.total_tokens == 30
            else:
                with pytest.raises(InstructorRetryException) as failure:
                    await run()
                exc = failure.value
                assert exc.failed_attempts and len(exc.failed_attempts) == exc.n_attempts == 2
                assert exc.create_kwargs is not None
                history = exc.create_kwargs["messages"]
                assert history is not messages and len(history) == len(messages) + 4
                failures.append(history)
            assert kwargs == snapshot
            assert kwargs["messages"] is messages

    assert len(retry_endpoint.calls) == 4
    assert retry_endpoint.responses == []
    for index, call in enumerate(retry_endpoint.calls):
        assert call["path"] == "/v1/chat/completions"
        body = call["body"]
        assert body["tools"] == snapshot["tools"]
        if index % 2 == 0:
            assert body["messages"] == snapshot["messages"]
        else:
            assert body["messages"][:2] == snapshot["messages"]
            assert len(body["messages"]) == 4
            assistant, feedback = body["messages"][-2:]
            assert assistant["role"] == "assistant"
            assert assistant["tool_calls"][0]["id"] == f"call_{index}"
            assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"name": "Ada"}
            assert feedback["role"] == "tool"
            assert feedback["tool_call_id"] == f"call_{index}"
            assert "age" in feedback["content"]
            assert "Field required" in feedback["content"]
    if failures:
        assert failures[0] is not failures[1]


def test_handle_reask_isolates_all_history_lists_with_real_sdk_response() -> None:
    response = _completion("call_missing_age", valid=False)
    tool_calls = response.choices[0].message.tool_calls
    assert tool_calls is not None
    assert tool_calls[0].type == "function"
    with pytest.raises(ValidationError) as failure:
        Answer.model_validate_json(tool_calls[0].function.arguments)
    messages = [{"role": "user", "content": "Ada is 37 years old."}]
    contents = [{"role": "user", "parts": [{"text": "Original contents"}]}]
    chat_history = [{"role": "USER", "message": "Original chat history"}]
    kwargs = {"messages": messages, "contents": contents, "chat_history": chat_history}
    snapshot = deepcopy(kwargs)

    reasked = handle_reask_kwargs(kwargs, Mode.TOOLS, response, failure.value, provider=Provider.OPENAI)

    assert kwargs == snapshot
    assert reasked["messages"] is not messages
    assert reasked["contents"] is not contents
    assert reasked["chat_history"] is not chat_history
    assert reasked["messages"][:1] == messages
    assert len(reasked["messages"]) == 3
    assert reasked["messages"][-1]["tool_call_id"] == "call_missing_age"
    assert "age" in reasked["messages"][-1]["content"]
    reasked["contents"].append({"role": "model", "parts": []})
    reasked["chat_history"].append({"role": "CHATBOT", "message": "Retry"})
    assert kwargs == snapshot


@given(st.text(), st.sampled_from(["content", "parts"]))
def test_only_writable_history_is_detached(text, field):
    """01469b69. Retry edits leave caller messages and opaque SDK objects intact."""
    opaque = object()
    history = [{field: [{"text": text}, opaque]}, opaque]
    kwargs = dict.fromkeys(("messages", "contents", "chat_history", "tools"), history)
    copied = isolate_retry_kwargs(kwargs)
    assert copied is not kwargs and copied["tools"] is history
    for key in ("messages", "contents", "chat_history"):
        turns = copied[key]
        assert turns.pop() is opaque
        assert turns[0][field][1] is opaque
        turns[0][field][0]["text"] += "!"
        assert history == [{field: [{"text": text}, opaque]}, opaque]
