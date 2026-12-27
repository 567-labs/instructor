"""Batch parsing preserves object payloads when validating Pydantic root models."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from uuid import UUID

import pytest
from pydantic import BaseModel, ConfigDict, RootModel

from instructor.batch import BatchError, BatchJob, BatchProcessor, BatchSuccess


pytestmark = pytest.mark.unit


class Document(BaseModel):
    root: str
    label: str = "document"


class RootDocument(RootModel[Document]):
    pass


class DefaultDocument(Document):
    root: str = "untitled"


class RootDefaultDocument(RootModel[DefaultDocument]):
    pass


def batch_result(provider: str, payload: dict[str, object]) -> str:
    if provider in {"openai", "mistral"}:
        return json.dumps(
            {
                "custom_id": "document-1",
                "response": {
                    "body": {"choices": [{"message": {"content": json.dumps(payload)}}]}
                },
            }
        )
    return json.dumps(
        {
            "custom_id": "document-1",
            "result": {
                "type": "succeeded",
                "message": {"content": [{"type": "tool_use", "input": payload}]},
            },
        }
    )


@pytest.mark.parametrize("provider", ["openai", "mistral", "anthropic"])
def test_batch_parsers_preserve_strict_json_validation(provider: str) -> None:
    class Event(BaseModel):
        model_config = ConfigDict(strict=True)
        day: date
        event_id: UUID
        count: int

    payload: dict[str, object] = {
        "day": "2026-03-14",
        "event_id": "3bb362cb-d914-4a8c-9927-a0b65af2dce2",
        "count": 2,
    }
    expected = Event.model_validate_json(json.dumps(payload))
    valid = batch_result(provider, payload)
    invalid = batch_result(provider, {**payload, "count": "2"})
    content = f"{valid}\n{invalid}"

    success, error = BatchProcessor(f"{provider}/model", Event).parse_results(content)
    assert isinstance(success, BatchSuccess)
    assert success.result == expected
    assert isinstance(error, BatchError)
    assert error.error_type == "parsing_error"
    assert error.raw_data == {**payload, "count": "2"}
    assert BatchJob.parse_from_string(content, Event) == (
        [expected],
        [json.loads(invalid)],
    )


def test_strict_nullable_root_accepts_a_json_date_but_not_missing_content() -> None:
    class Day(RootModel[date | None]):
        model_config = ConfigDict(strict=True)

    def row(custom_id: str, content: str | None) -> str:
        record = json.loads(batch_result("openai", {}))
        record["custom_id"] = custom_id
        record["response"]["body"]["choices"][0]["message"]["content"] = content
        return json.dumps(record)

    valid = row("date", '"2026-01-02"')
    missing = row("missing", None)
    content = f"{valid}\n{missing}"
    expected = Day(root=date(2026, 1, 2))

    success, error = BatchProcessor("openai/model", Day).parse_results(content)
    assert isinstance(success, BatchSuccess)
    assert success.result == expected
    assert isinstance(error, BatchError)
    assert error.custom_id == "missing"
    assert error.error_type == "extraction_error"
    assert BatchJob.parse_from_string(content, Day) == (
        [expected],
        [json.loads(missing)],
    )


@pytest.mark.parametrize("input_present", [False, True])
def test_anthropic_missing_tool_input_is_not_an_empty_result(
    input_present: bool,
) -> None:
    record = json.loads(batch_result("anthropic", {}))
    tool = record["result"]["message"]["content"][0]
    if input_present:
        tool["input"] = None
    else:
        del tool["input"]
    content = json.dumps(record)

    results = BatchProcessor("anthropic/model", RootDefaultDocument).parse_results(
        content
    )

    assert len(results) == 1
    assert isinstance(results[0], BatchError)
    assert results[0].custom_id == "document-1"
    assert results[0].raw_data == record
    assert BatchJob.parse_from_string(content, RootDefaultDocument) == ([], [record])


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("payload", [[1], "invalid", 17])
def test_invalid_non_object_payload_preserves_request_id(
    provider: str, payload: object
) -> None:
    record = json.loads(batch_result(provider, {}))
    if provider == "openai":
        record["response"]["body"]["choices"][0]["message"]["content"] = json.dumps(
            payload
        )
    else:
        record["result"]["message"]["content"] = [
            {"type": "text", "text": json.dumps(payload)}
        ]
    results = BatchProcessor(f"{provider}/model", RootDocument).parse_results(
        json.dumps(record) + "\n" + batch_result(provider, {"root": "Ada"})
    )

    assert len(results) == 2
    assert isinstance(results[0], BatchError)
    assert results[0].custom_id == "document-1"
    assert results[0].error_type == "parsing_error"
    assert results[0].raw_data == record
    assert isinstance(results[1], BatchSuccess)


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("payload", [{"root": "Ada"}, {"root": "Ada", "label": "note"}])
@pytest.mark.parametrize("response_model", [Document, RootDocument])
def test_batch_parsing_validates_root_model_object(
    provider: str,
    payload: dict[str, object],
    response_model: type[Document] | type[RootDocument],
) -> None:
    processor = BatchProcessor(f"{provider}/model", response_model)

    results = processor.parse_results(batch_result(provider, payload))

    assert len(results) == 1
    assert isinstance(results[0], BatchSuccess)
    assert results[0].custom_id == "document-1"
    assert results[0].result == response_model.model_validate(payload)


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_batch_parsing_preserves_invalid_root_model_error(provider: str) -> None:
    payload: dict[str, object] = {"root": 17}
    processor = BatchProcessor(f"{provider}/model", RootDocument)

    results = processor.parse_results(batch_result(provider, payload))

    assert len(results) == 1
    assert isinstance(results[0], BatchError)
    assert results[0].custom_id == "document-1"
    assert results[0].error_type == "parsing_error"
    assert results[0].raw_data == payload


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("payload", [{"root": "Ada"}, {"root": "Ada", "label": "note"}])
@pytest.mark.parametrize("response_model", [Document, RootDocument])
def test_batch_job_string_parser_validates_root_model_object(
    provider: str,
    payload: dict[str, object],
    response_model: type[Document] | type[RootDocument],
) -> None:
    results, errors = BatchJob.parse_from_string(
        batch_result(provider, payload), response_model
    )

    assert results == [response_model.model_validate(payload)]
    assert errors == []


@pytest.mark.parametrize(
    ("provider", "stop", "truncated"),
    [
        ("openai", "stop", False),
        ("openai", "length", True),
        ("anthropic", "tool_use", False),
        ("anthropic", "max_tokens", True),
    ],
)
def test_batch_job_string_parser_rejects_token_limited_records(
    provider: str, stop: str, truncated: bool
) -> None:
    record = json.loads(batch_result(provider, {"root": "Ada"}))
    if provider == "openai":
        record["response"]["body"]["choices"][0]["finish_reason"] = stop
    else:
        record["result"]["message"]["stop_reason"] = stop

    parsed = BatchJob.parse_from_string(json.dumps(record), Document)

    assert parsed == (([], [record]) if truncated else ([Document(root="Ada")], []))


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_batch_job_file_parser_preserves_root_model_and_invalid_record(
    provider: str, tmp_path: Path
) -> None:
    valid = batch_result(provider, {"root": "Ada"})
    invalid = batch_result(provider, {"root": 17})
    result_file = tmp_path / "results.jsonl"
    result_file.write_text(f"{valid}\n{invalid}\n", encoding="utf-8")

    results, errors = BatchJob.parse_from_file(str(result_file), RootDocument)

    assert results == [RootDocument(root=Document(root="Ada"))]
    assert errors == [json.loads(invalid)]


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("response_model", [DefaultDocument, RootDefaultDocument])
def test_batch_parsing_validates_empty_object_with_defaults(
    provider: str,
    response_model: type[DefaultDocument] | type[RootDefaultDocument],
) -> None:
    processor = BatchProcessor(f"{provider}/model", response_model)

    results = processor.parse_results(batch_result(provider, {}))

    assert len(results) == 1
    assert isinstance(results[0], BatchSuccess)
    assert results[0].result == response_model.model_validate({})


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("response_model", [DefaultDocument, RootDefaultDocument])
def test_batch_job_parses_empty_object_with_defaults(
    provider: str,
    response_model: type[DefaultDocument] | type[RootDefaultDocument],
    tmp_path: Path,
) -> None:
    record = batch_result(provider, {})
    result_file = tmp_path / "results.jsonl"
    result_file.write_text(record, encoding="utf-8")

    expected = ([response_model.model_validate({})], [])
    assert BatchJob.parse_from_string(record, response_model) == expected
    assert BatchJob.parse_from_file(str(result_file), response_model) == expected
