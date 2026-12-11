"""Strict schemas, caller options and failed tool calls on the Responses API."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import given, strategies as st
from openai import pydantic_function_tool
from openai.types.responses import Response, ResponseFunctionToolCall
from openai.types.responses.response import IncompleteDetails
from pydantic import BaseModel, model_validator

from instructor.core.exceptions import IncompleteOutputException
from instructor.mode import Mode
from instructor.processing.response import handle_reask_kwargs
from instructor.v2.providers.openai.handlers import OpenAIResponsesToolsHandler

handler = OpenAIResponsesToolsHandler()


class Person(BaseModel):
    """Extract a structured response for the user."""

    name: str


@given(count=st.integers(0, 4), choice=st.sampled_from([None, "auto", "none", "required"]))
def test_response_tool_is_appended_without_overriding_caller_choice(count, choice):
    """20c01558. Extra tools and choices cannot strip a response model description."""
    tools = [{"type": "function", "name": f"extra{i}"} for i in range(count)]
    options: dict[str, Any] = {"tools": tools} if tools else {}
    if choice:
        options["tool_choice"] = choice
    _, request = handler.prepare_request(Person, options)
    function = pydantic_function_tool(Person)["function"]
    assert len(tools) == count
    assert request["tools"][:-1] == tools
    tool = request["tools"][-1]
    assert tool["description"] == function["description"]
    assert tool["type"] == "function" and tool["name"] == "Person"
    assert request.get("tool_choice") == (choice or (None if tools else {"type": "function", "name": "Person"}))


@pytest.mark.parametrize(
    "format", [None, "json_object", {"type": "text"}, {"type": "json_schema", "name": "Other", "schema": {}}]
)
def test_reconcile_text_with_the_tool_schema_without_mutating_the_input(format):
    text = {"verbosity": "low", "format": format}
    _, request = handler.prepare_request(Person, {"text": text})
    schema = pydantic_function_tool(Person)["function"]["parameters"]
    assert schema["additionalProperties"] is False
    assert request["text"] == {
        "verbosity": "low",
        "format": {"type": "json_schema", "name": "Person", "strict": True, "schema": schema},
    }
    assert text["format"] is format and request["text"] is not text
    assert request["text"]["format"]["schema"] == request["tools"][0]["parameters"]
    _, matching = handler.prepare_request(Person, {"text": request["text"]})
    assert matching["text"] is request["text"]
    assert "text" not in handler.prepare_request(None, {})[1]


@given(arguments=st.lists(st.sampled_from([None, "", "  {} ", "{}", '{"name": 123}']), max_size=5))
def test_corrections_skip_reasoning_and_identify_each_failed_call(arguments):
    """3b868120. Reasoning items have no arguments and never produce tool corrections."""
    output = [SimpleNamespace(type="reasoning")]
    output.extend(
        SimpleNamespace(type="function_call", name="Person", call_id=f"id{i}", arguments=a)
        for i, a in enumerate(arguments)
    )
    prompt = {"role": "user", "content": "extract"}
    messages = handle_reask_kwargs(
        kwargs={"messages": [prompt]},
        mode=Mode.RESPONSES_TOOLS,
        response=SimpleNamespace(output=output),
        exception=ValueError("Field required"),
    )["messages"]
    assert messages[0] == prompt
    assert len(messages) == 1 + max(1, len(arguments))
    for i, message in enumerate(messages[1:]):
        assert message["role"] == "user"
        text = message["content"]
        assert "Field required" in text and "Validation Error found" in text
        if not arguments:
            assert "Recall the function correctly" in text
            continue
        assert f"tool call name=Person, id=id{i}" in text
        if arguments[i] and "name" in arguments[i]:
            assert "fix the errors with" in text and arguments[i] in text
        else:
            assert "empty arguments" in text and "MUST populate ALL required fields" in text
            assert "fix the errors with" not in text


def completion(arguments, *, incomplete=False, reason=None):
    return Response(
        id="resp_local",
        created_at=1,
        model="local",
        object="response",
        status="incomplete" if incomplete else "completed",
        incomplete_details=IncompleteDetails(reason=reason) if incomplete else None,
        metadata={"trace": "original"},
        output=[
            ResponseFunctionToolCall(
                type="function_call", call_id="call_1", name="Answer", arguments=arguments, status="completed"
            )
        ],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )


@pytest.fixture
def answer():
    calls = []

    class Answer(BaseModel):
        name: str = "Ada"

        @model_validator(mode="after")
        def track(self) -> Answer:
            calls.append(self.name)
            return self

    return Answer, calls


@pytest.mark.parametrize("reason", ["max_output_tokens", "content_filter", None])
@pytest.mark.parametrize("arguments", ['{"name":"Ada"}', "{}", '{"name":1}'])
def test_incomplete_fails_before_validation(answer, reason, arguments):
    model, calls = answer
    response = completion(arguments, incomplete=True, reason=reason)
    original = response.model_dump()
    with pytest.raises(IncompleteOutputException, match="incomplete") as caught:
        handler.parse_response(response, model)
    assert caught.value.last_completion is response and response.model_dump() == original
    assert reason in str(caught.value) if reason else "max_tokens" not in str(caught.value)
    assert calls == []


def test_empty_completed_call_warns_and_validates_default(answer, caplog):
    model, calls = answer
    response = completion("{}")
    result = handler.parse_response(response, model)
    assert type(result) is model and result.name == "Ada"
    assert calls == ["Ada"] and result._raw_response is response
    assert "empty arguments" in caplog.text
