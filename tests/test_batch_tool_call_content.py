"""Batch parsing accepts tool call results whose message content is blank."""

from __future__ import annotations

import json

import pytest
from pydantic import BaseModel

from instructor.batch import BatchJob


pytestmark = pytest.mark.unit


class Person(BaseModel):
    name: str
    age: int


def tool_call_record(content: object) -> str:
    message: dict[str, object] = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "Person",
                    "arguments": json.dumps({"name": "Ada", "age": 36}),
                },
            }
        ],
    }
    if content is not None:
        message["content"] = content
    return json.dumps(
        {
            "custom_id": "person-1",
            "response": {
                "body": {
                    "choices": [{"finish_reason": "tool_calls", "message": message}]
                }
            },
        }
    )


@pytest.mark.parametrize("content", ["", "   ", "\n\t "])
def test_blank_content_does_not_discard_tool_call_results(content: str) -> None:
    results, errors = BatchJob.parse_from_string(tool_call_record(content), Person)

    assert results == [Person(name="Ada", age=36)]
    assert errors == []


def test_missing_content_still_parses_tool_call_results() -> None:
    results, errors = BatchJob.parse_from_string(tool_call_record(None), Person)

    assert results == [Person(name="Ada", age=36)]
    assert errors == []


def test_blank_content_without_tool_calls_is_reported_as_an_error() -> None:
    record = json.dumps(
        {
            "custom_id": "person-1",
            "response": {
                "body": {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "  "},
                        }
                    ]
                }
            },
        }
    )

    results, errors = BatchJob.parse_from_string(record, Person)

    assert results == []
    assert len(errors) == 1
