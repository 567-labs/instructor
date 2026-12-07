"""BatchJob still reads tool-call arguments when message content is blank."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import BaseModel

from instructor.batch import BatchJob

pytestmark = pytest.mark.unit


class Person(BaseModel):
    name: str
    age: int


def openai_record(
    *,
    content: object = "",
    include_content: bool = True,
    arguments: str = '{"name": "Ada", "age": 36}',
    finish_reason: str = "tool_calls",
) -> str:
    message: dict[str, object] = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "Person", "arguments": arguments},
            }
        ],
    }
    if include_content:
        message["content"] = content
    return json.dumps(
        {
            "custom_id": "person-1",
            "response": {
                "body": {
                    "choices": [
                        {
                            "finish_reason": finish_reason,
                            "message": message,
                        }
                    ]
                }
            },
        }
    )


@pytest.mark.parametrize("content", ["", " ", "\n", "\t", " \r\n\t "])
def test_blank_content_uses_tool_call_arguments(content: str) -> None:
    results, errors = BatchJob.parse_from_string(openai_record(content=content), Person)

    assert results == [Person(name="Ada", age=36)]
    assert errors == []


@pytest.mark.parametrize(
    "record",
    [
        openai_record(content=None),
        openai_record(include_content=False),
    ],
)
def test_missing_content_still_uses_tool_call_arguments(record: str) -> None:
    results, errors = BatchJob.parse_from_string(record, Person)

    assert results == [Person(name="Ada", age=36)]
    assert errors == []


def test_json_content_is_still_preferred_over_tool_calls() -> None:
    record = openai_record(
        content='{"name": "Grace", "age": 41}',
        arguments='{"name": "Ada", "age": 36}',
    )

    results, errors = BatchJob.parse_from_string(record, Person)

    assert results == [Person(name="Grace", age=41)]
    assert errors == []


def test_token_limit_still_rejects_a_blank_tool_call() -> None:
    record = openai_record(content="", finish_reason="length")

    results, errors = BatchJob.parse_from_string(record, Person)

    assert results == []
    assert errors == [json.loads(record)]


def test_file_parser_accepts_blank_tool_content(tmp_path: Path) -> None:
    result_file = tmp_path / "results.jsonl"
    result_file.write_text(openai_record(content=" \n") + "\n", encoding="utf-8")

    results, errors = BatchJob.parse_from_file(str(result_file), Person)

    assert results == [Person(name="Ada", age=36)]
    assert errors == []
