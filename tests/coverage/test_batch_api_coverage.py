"""Coverage for the public batch parsing, request, and result APIs."""

from __future__ import annotations

import io
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, strategies as st
from openai.types import Batch
from pydantic import BaseModel, ValidationError

from instructor.batch import (
    BatchError,
    BatchJob,
    BatchJobInfo,
    BatchProcessor,
    BatchRequest,
    BatchStatus,
    BatchSuccess,
    extract_results,
    filter_errors,
    filter_successful,
    get_results_by_custom_id,
)
from tests.coverage._batch import Person, blocks, chat

pytestmark = pytest.mark.unit


class PersonGroup(BaseModel):
    people: list[Person]


class TypelessResponse(BaseModel):
    value: str

    @classmethod
    def model_json_schema(cls, *_args, **_kwargs) -> dict:
        return {"properties": {"value": {"type": "string"}}, "required": ["value"]}


class RestrictedResponse(BaseModel):
    value: str

    @classmethod
    def model_json_schema(cls, *_args, **_kwargs) -> dict:
        return {
            "type": "object",
            "additionalProperties": True,
            "properties": {"value": {"type": "string"}, "forbidden": False},
            "required": ["value"],
        }


@given(st.text(max_size=40), st.integers(0, 150))
@example("Renée", 30)
def test_legacy_batch_job_accepts_four_envelopes_and_preserves_failed_rows(name, age):
    """3c2318ed, 57f47357, aab61f59, d78cf7e7. Each nonblank row belongs to exactly one outcome."""
    users = [Person(name=f"{name}{index}", age=age + index) for index in range(4)]
    call = {"function": {"arguments": users[1].model_dump_json()}}
    image = {"type": "image", "source": {}}
    good = [
        chat(content=users[0].model_dump_json()),
        chat(content={"ignored": True}, tool_calls=[call]),
        blocks({"type": "text", "text": "calling"}, {"type": "tool_use", "input": users[2].model_dump()}),
        blocks(image, {"type": "text", "text": users[3].model_dump_json()}),
    ]
    bad = [
        chat(content='{"name":"No age"}'),
        chat(content="broken"),
        chat(role="assistant"),
        {"response": {"body": {}}},
        blocks(),
        blocks(image),
        blocks({"type": "text", "text": "broken"}),
    ]
    records = [dict(v, custom_id=str(i)) for i, v in enumerate(good + bad)]
    content = "\n  \n".join(json.dumps(row, ensure_ascii=False) for row in records) + "\n{invalid\n"
    successes, errors = BatchJob.parse_from_string(content, Person)
    with TemporaryDirectory() as folder:
        path = Path(folder, "results.jsonl")
        path.write_text(content, encoding="utf-8")
        assert BatchJob.parse_from_file(str(path), Person) == (successes, errors)
    assert successes == users
    assert errors == [*records[len(good) :], {"error": "Failed to parse JSON", "raw_line": "{invalid"}]


@given(st.integers(0, 2**31 - 10), st.integers(0, 10_000), st.integers(0, 10_000))
def test_openai_job_preserves_distinct_times_counts_and_file_ids(epoch, completed, failed):
    """2482a16a. Both error shapes expose the first provider diagnostic."""
    events = ("created_at", "in_progress_at", "completed_at", "failed_at", "cancelled_at", "expired_at", "expires_at")
    times = {key: epoch + i for i, key in enumerate(events)}
    counts = dict(total=completed + failed, completed=completed, failed=failed)
    files = {f"{name}_file_id": name for name in ("input", "output", "error")}
    error = dict(type="invalid_request", code="bad", message="bad input")
    details = dict(metadata={"tenant": "example"}, endpoint="/v1/chat/completions", completion_window="24h")
    payload = dict(
        id="job",
        status="failed",
        errors=error if completed % 2 else {"data": [error, {}]},
        request_counts=counts,
        **files,
        **times,
        **details,
    )
    job = BatchJobInfo.from_openai(payload)
    assert (job.id, job.provider, job.raw_status, job.status) == ("job", "openai", "failed", BatchStatus.FAILED)
    assert job.raw_data == payload
    times["started_at"] = times.pop("in_progress_at")
    assert job.timestamps.model_dump() == {k: datetime.fromtimestamp(t, timezone.utc) for k, t in times.items()}
    assert job.request_counts.model_dump(exclude_none=True) == counts
    assert job.files.model_dump(exclude_none=True) == files
    assert job.error and job.error.model_dump() == {f"error_{k}": v for k, v in error.items()}
    assert job.model_dump(include=set(details)) == details


def test_unknown_status_and_absent_fields_are_safe():
    openai = BatchJobInfo.from_openai(dict(id="1", status="queued"))
    anthropic = BatchJobInfo.from_anthropic(dict(id="2", processing_status="queued"))
    assert anthropic.request_counts.total == 0
    for job in (openai, anthropic):
        assert job.status is BatchStatus.PENDING
        assert job.timestamps.model_dump(exclude_none=True) == {}
        assert job.error is None


@given(st.none() | st.integers(0, 500), st.none() | st.dictionaries(st.text(), st.text(), max_size=3))
def test_openai_accepts_nullable_sdk_mappings(total, metadata):
    """2482a16a. Missing counts remain unknown while missing metadata becomes empty."""
    counts = None if total is None else dict(total=total, completed=total // 2, failed=0)
    batch = Batch.model_validate(
        dict(
            id="id",
            object="batch",
            endpoint="/v1/chat/completions",
            input_file_id="input",
            completion_window="24h",
            created_at=1,
            status="validating",
            request_counts=counts,
            metadata=metadata,
        )
    )
    job = BatchJobInfo.from_openai(batch.model_dump())
    assert job.id == batch.id
    assert job.status is BatchStatus.PENDING
    assert job.request_counts.model_dump(exclude_none=True) == (counts or {})
    assert job.metadata == (metadata or {})
    assert job.raw_data == batch.model_dump()


@given(st.datetimes(timezones=st.just(timezone.utc)))
def test_anthropic_times_accept_both_iso_and_sdk_datetimes(when):
    payload = dict(
        id="msg",
        processing_status="ended",
        results_url="https://example.org",
        created_at=when,
        expires_at=when.isoformat().replace("+00:00", "Z"),
        cancel_initiated_at="invalid",
        ended_at=17,
    )
    job = BatchJobInfo.from_anthropic(payload)
    assert job.id == "msg" and job.provider == "anthropic"
    assert job.timestamps.model_dump(exclude_none=True) == dict(created_at=when, started_at=when, expires_at=when)
    assert job.raw_data == payload
    assert job.files.results_url == payload["results_url"]


def request(model, *, messages=None, strict=True):
    return BatchRequest(custom_id="row", model="model", response_model=model, messages=messages or [], strict=strict)


def test_openai_makes_nested_array_and_definition_schemas_strict():
    result = request(PersonGroup).to_openai_format()
    assert result["custom_id"] == "row" and result["method"] == "POST"
    schema = result["body"]["response_format"]["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["people"]["type"] == "array"
    assert schema["$defs"]["Person"]["additionalProperties"] is False


def test_permissive_mappings_preserve_the_value_type():
    class Inventory(BaseModel):
        counts: dict[str, int]

    class Warehouse(BaseModel):
        inventories: list[Inventory]

    result = request(Warehouse, strict=False).to_openai_format()
    schema = result["body"]["response_format"]["json_schema"]["schema"]
    item = schema["$defs"]["Inventory"]
    assert "additionalProperties" not in schema and "additionalProperties" not in item
    assert item["properties"]["counts"]["additionalProperties"] == {"type": "integer"}


def test_boolean_property_survives_both_dialects():
    row = request(RestrictedResponse)
    chat_schema = row.to_openai_format()["body"]["response_format"]["json_schema"]["schema"]
    tool = row.to_anthropic_format()["params"]["tools"][0]["input_schema"]
    assert chat_schema["additionalProperties"] is False and tool["additionalProperties"] is True
    assert chat_schema["properties"]["forbidden"] is tool["properties"]["forbidden"] is False
    assert tool["type"] == "object"


@given(st.lists(st.text(min_size=1, max_size=28), min_size=1, max_size=8), st.booleans())
def test_interleaved_batch_system_messages_preserve_turns_and_cache_markers(lines, mixed):
    users = [dict(role="user", content=str(i)) for i in range(len(lines))]
    messages = [
        turn for text, user in zip(lines, users, strict=True) for turn in (dict(role="system", content=text), user)
    ]
    cache = dict(type="text", text="policy", cache_control={"type": "ephemeral"})
    if mixed:
        messages.insert(1, dict(role="system", content=[cache]))
    row = request(TypelessResponse, messages=messages)
    original = deepcopy(messages)
    result = row.to_anthropic_format()
    blocks = [dict(type="text", text=text) for text in lines]
    batch = BatchProcessor("anthropic/model", TypelessResponse)
    lines_out = batch.create_batch_from_messages([[], messages], custom_ids=["empty", "row"]).getvalue().splitlines()
    assert lines_out[1] == json.dumps(result).encode()
    assert result["custom_id"] == "row"
    params = result["params"]
    assert params["messages"] == users
    assert params["system"] == ([blocks[0], cache, *blocks[1:]] if mixed else "\n\n".join(lines))
    assert params["tools"][0]["input_schema"] == {
        "type": "object",
        "additionalProperties": False,
        **TypelessResponse.model_json_schema(),
    }
    assert row.messages == messages == original


def test_batch_request_rejects_an_unsupported_provider():
    with pytest.raises(ValueError, match="Unsupported provider: unknown"):
        request(Person).save_to_file(io.BytesIO(), "unknown")


def test_batch_result_helpers_keep_successes_errors_and_custom_ids() -> None:
    ada = BatchSuccess(custom_id="request-1", result=Person(name="Ada", age=36))
    failure = BatchError(
        custom_id="request-2", error_type="rate_limit", error_message="try later", raw_data={"status": 429}
    )
    grace = BatchSuccess(custom_id="request-3", result=Person(name="Grace", age=42))
    results = [ada, failure, grace]

    assert filter_successful(results) == [ada, grace]
    assert filter_errors(results) == [failure]
    assert extract_results(results) == [ada.result, grace.result]
    assert get_results_by_custom_id(results) == {"request-1": ada, "request-2": failure, "request-3": grace}


@given(
    st.dictionaries(
        st.sampled_from(["processing", "succeeded", "errored", "canceled", "expired"]), st.integers(0, 100_000)
    )
)
def test_anthropic_total_includes_every_outcome(counts):
    """8f06d29e. Expired and canceled requests count toward total jobs."""
    job = BatchJobInfo.from_anthropic({"id": "job", "processing_status": "ended", "request_counts": counts})
    expected = {"cancelled" if k == "canceled" else k: v for k, v in counts.items()}
    assert job.request_counts.model_dump(exclude_none=True) == {"total": sum(counts.values()), **expected}


def test_result_tags_cannot_contradict_the_payload():
    with pytest.raises(ValidationError, match="success"):
        BatchSuccess[Person].model_validate({"custom_id": "id", "result": {"name": "a", "age": 0}, "success": False})
    with pytest.raises(ValidationError, match="success"):
        BatchError.model_validate({"custom_id": "id", "error_type": "e", "error_message": "error", "success": True})
