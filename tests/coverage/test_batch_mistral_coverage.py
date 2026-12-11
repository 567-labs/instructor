"""Behavior tests for the Mistral batch provider.

Covers both Mistral SDK export layouts, the request/response contracts and the
job-status normalization, without contacting the API.
"""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import pytest
from hypothesis import given, settings, strategies as st
from pydantic import BaseModel

from instructor.batch import BatchError, BatchProcessor, BatchSuccess
from instructor.batch.models import BatchJobInfo, BatchStatus
from instructor.batch.providers import mistral as mistral_module
from instructor.batch.providers.mistral import MistralProvider
from tests.coverage._batch import Person, UploadOptions, chat, read

pytestmark = pytest.mark.unit


CREATED_AT = 1735784800  # 2025-01-02T02:26:40Z


class Team(BaseModel):
    members: list[Person]


class Job(BaseModel):
    """Fields shared by SDK 1.x BatchJobOut and 2.x BatchJob."""

    id: str = "batch_123"
    status: str = "SUCCESS"
    created_at: int = CREATED_AT
    started_at: int = CREATED_AT + 5
    completed_at: int = CREATED_AT + 65
    input_files: list[str] = ["file_in"]
    output_file: str | None = "file_out"
    total_requests: int = 2
    completed_requests: int = 2
    succeeded_requests: int = 2
    failed_requests: int = 0
    model: str = "mistral-small-latest"
    endpoint: str = "/v1/chat/completions"


def test_client_type_resolves_the_installed_sdk() -> None:
    pytest.importorskip("mistralai")

    client_type = mistral_module._load_mistral_client_type()

    assert client_type is not None
    assert client_type.__name__ == "Mistral"


def test_missing_sdk_raises_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mistral_module, "_load_mistral_client_type", lambda: None)

    with pytest.raises(RuntimeError, match="require the mistralai package"):
        MistralProvider().get_status("batch_123")


@pytest.fixture
def sdk(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    jobs = Mock()
    jobs.get.return_value = jobs.create.return_value = Job()
    client = SimpleNamespace(batch=SimpleNamespace(jobs=jobs), files=Mock(), jobs=jobs)

    def factory(*, api_key):
        assert api_key == "test-key"
        return client

    monkeypatch.setattr(mistral_module, "_load_mistral_client_type", lambda: factory)
    return client


def test_missing_key(monkeypatch, sdk):
    monkeypatch.delenv("MISTRAL_API_KEY")
    with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
        MistralProvider().get_status("batch_123")
    sdk.jobs.get.assert_not_called()


@pytest.mark.parametrize("memory", [False, True])
def test_submit(sdk, tmp_path, memory):
    data = b'{"custom_id":"request-0","body":{"messages":[]}}\n'
    buffer = io.BytesIO(data)
    buffer.seek(len(data))
    path = tmp_path / "batch.jsonl"
    path.write_bytes(data)

    def upload(*, file, purpose):
        assert purpose == "batch" and file["file_name"] == "batch.jsonl"
        assert file["content"].read() == data
        return SimpleNamespace(id="file_in")

    sdk.files.upload.side_effect = upload
    model = "large" if memory else "small"
    options: UploadOptions = dict(endpoint="/v1/embeddings") if memory else dict(metadata={"description": "job"})
    job = MistralProvider().submit_batch(buffer if memory else str(path), model=model, **options)
    assert job == "batch_123" and not buffer.closed
    sdk.files.upload.assert_called_once()
    sdk.jobs.create.assert_called_once_with(
        input_files=["file_in"],
        model=model,
        metadata=options.get("metadata", {}),
        endpoint=options.get("endpoint", "/v1/chat/completions"),
    )


@pytest.mark.parametrize("model", [None, "other"])
def test_processor_forwards_model(sdk, model):
    processor = BatchProcessor("mistral/small", Person)
    options = {"model": model} if model else {}
    assert processor.submit_batch(io.BytesIO(b"{}"), **options) == "batch_123"
    assert sdk.jobs.create.call_args.kwargs["model"] == (model or "small")


def test_refuse_invalid_submission(sdk):
    with pytest.raises(ValueError, match="require a model"):
        MistralProvider().submit_batch("batch.jsonl")
    with pytest.raises(ValueError, match="Unsupported file_path_or_buffer type"):
        MistralProvider().submit_batch(cast(Any, object()), model="m")
    sdk.files.upload.assert_not_called()


def test_job_actions(sdk):
    ref = "batch_123"
    provider = MistralProvider()
    sdk.jobs.get.return_value = Job(status="RUNNING", succeeded_requests=1, failed_requests=1)
    assert provider.get_status(ref) == dict(
        id=ref, status="RUNNING", created_at=CREATED_AT, request_counts=dict(total=2, succeeded=1, failed=1)
    )
    sdk.jobs.get.assert_called_once_with(job_id=ref)
    cancelled = sdk.jobs.cancel.return_value = Job(status="CANCELLATION_REQUESTED")
    assert provider.cancel_batch(ref) == cancelled.model_dump()
    sdk.jobs.cancel.assert_called_once_with(job_id=ref)
    deleted = sdk.jobs.delete.return_value = dict(id=ref, object="batch", deleted=True)
    assert provider.delete_batch(ref) == deleted
    sdk.jobs.delete.assert_called_once_with(job_id=ref)
    del sdk.jobs.delete
    with pytest.raises(NotImplementedError, match="requires mistralai>=2.0.0"):
        provider.delete_batch(ref)


@pytest.mark.parametrize("count", [0, 5])
def test_limit_listed_jobs(sdk, count):
    sdk.jobs.list.return_value.data = [Job(id=str(i)) for i in range(count)]
    jobs = MistralProvider().list_batches(2)
    sdk.jobs.list.assert_called_once_with(page_size=2)
    assert [(job.id, job.provider) for job in jobs] == [(str(i), "mistral") for i in range(min(count, 2))]


@given(text=st.text(max_size=60), step=st.integers(0, 8))
@settings(max_examples=25)
def test_download_closes_and_preserves_bytes(download, text, step):
    """29119abb. Mistral results retain every byte and trailing newline across chunk boundaries."""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    data = ("東" + text + "\r\n").encode()
    result = io.BytesIO(data)
    client = Mock()
    client.batch.jobs.get.return_value = Job()
    if step:
        chunks = Mock(return_value=(data[i : i + step] for i in range(0, len(data), step)))
        client.files.download.return_value = SimpleNamespace(iter_bytes=chunks, close=result.close)
    else:
        client.files.download.return_value = result
    provider = MistralProvider()
    with TemporaryDirectory() as directory, patch.object(provider, "_client", return_value=client):
        assert read(provider, Path(directory), download) == data.decode()
    assert result.closed
    if step:
        chunks.assert_called_once_with(chunk_size=65536)
    client.files.download.assert_called_once_with(file_id="file_out")


@pytest.mark.parametrize(
    "job, message",
    [
        (Job(status="RUNNING"), "Batch not completed, status: RUNNING"),
        (Job(status="FAILED"), "Batch not completed, status: FAILED"),
        (
            Job(succeeded_requests=0, failed_requests=3, total_requests=3, completed_requests=3),
            "All 3 batch requests failed",
        ),
        (Job(output_file=None), "Batch has no output file ID available"),
    ],
)
def test_refuse_unusable_jobs(sdk, tmp_path, download, job, message):
    sdk.jobs.get.return_value = job
    with pytest.raises(RuntimeError, match=message):
        read(MistralProvider(), tmp_path, download)
    sdk.files.download.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("stream", [False, True])
def test_interrupted_download(sdk, tmp_path, stream):
    path = tmp_path / "results.jsonl"
    path.write_bytes(b"previous")
    failure = OSError("download interrupted")

    def chunks(*, chunk_size):
        assert chunk_size == 65536
        yield b"partial"
        raise failure

    response = SimpleNamespace(close=Mock(), read=Mock(side_effect=failure))
    if stream:
        response.iter_bytes = chunks
    sdk.files.download.return_value = response
    with pytest.raises(RuntimeError, match="download interrupted") as caught:
        read(MistralProvider(), tmp_path, True)
    assert caught.value.__cause__ is failure
    response.close.assert_called_once()
    assert path.read_bytes() == b"previous" and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "raw_status, expected",
    [
        ("QUEUED", BatchStatus.PENDING),
        ("RUNNING", BatchStatus.PROCESSING),
        ("SUCCESS", BatchStatus.COMPLETED),
        ("FAILED", BatchStatus.FAILED),
        ("TIMEOUT_EXCEEDED", BatchStatus.EXPIRED),
        ("CANCELLATION_REQUESTED", BatchStatus.CANCELLED),
        ("CANCELLED", BatchStatus.CANCELLED),
        ("SOMETHING_NEW", BatchStatus.PENDING),
    ],
)
def test_from_mistral_maps_every_status(raw_status: str, expected: BatchStatus) -> None:
    info = BatchJobInfo.from_mistral(Job(status=raw_status).model_dump())

    assert info.status is expected
    assert info.raw_status == raw_status


def test_mistral_job_details():
    raw = Job().model_dump()
    job = BatchJobInfo.from_mistral(raw)
    assert job.error is None and job.raw_data == raw
    assert (job.provider, job.model, job.endpoint) == ("mistral", raw["model"], raw["endpoint"])
    assert job.files.model_dump(exclude_none=True) == dict(input_file_id="file_in", output_file_id="file_out")
    assert job.request_counts.model_dump(exclude_none=True) == dict(total=2, completed=2, succeeded=2, failed=0)
    times = job.timestamps.model_dump(exclude_none=True)
    assert {k: t.timestamp() for k, t in times.items()} == {
        k: raw[k] for k in ("created_at", "started_at", "completed_at")
    }


def test_mistral_job_without_files_exposes_error():
    job = BatchJobInfo.from_mistral(
        dict(id="id", status="FAILED", errors=[{"message": "missing model"}], input_files=[], metadata=None)
    )
    assert job.error and (job.error.error_type, job.error.error_message) == ("mistral_error", "missing model")
    assert job.files.input_file_id is job.timestamps.created_at is None
    assert job.metadata == {}


@given(st.integers(0, 2**31 - 1), st.sampled_from([None, 10**100, "invalid", True]))
def test_mistral_timestamp_encodings(epoch, invalid):
    date = datetime.fromtimestamp(epoch, timezone.utc)
    for valid in (date, date.isoformat().replace("+00:00", "Z"), epoch):
        job = BatchJobInfo.from_mistral(dict(id="job", created_at=valid, completed_at=invalid))
        assert job.timestamps.created_at == date
        assert job.timestamps.completed_at is None


@pytest.mark.parametrize("model", [Person, Team])
def test_batch_model_belongs_on_the_job_and_schema_on_each_row(model):
    processor = BatchProcessor("mistral/mistral-small-latest", model)
    messages = [dict(role="user", content="Ada is 36")]
    buffer = processor.create_batch_from_messages([messages], max_tokens=90, temperature=0.2)
    assert isinstance(buffer, io.BytesIO)
    row = json.loads(buffer.read())
    fmt = row["body"].pop("response_format")
    assert row == dict(custom_id="request-0", body=dict(messages=messages, max_tokens=90, temperature=0.2))
    assert fmt["type"] == "json_schema"
    spec = fmt["json_schema"]
    assert spec["name"] == model.__name__ and spec["strict"] is True
    schema = spec["schema"]
    assert schema["additionalProperties"] is False
    person = schema if model is Person else schema["$defs"]["Person"]
    assert person["additionalProperties"] is False
    assert set(person["properties"]) == {"name", "age"}


@given(st.text(max_size=40))
def test_parse_results_preserves_mistral_response_order_and_errors(name):
    person = Person(name=name, age=36)
    rows = [
        chat(role="assistant", content=person.model_dump_json()),
        chat(role="assistant", content="not json"),
        dict(response=None, error=dict(type="invalid_request_error", message="missing model")),
        dict(error="rate limited"),
    ]
    content = "\n".join(json.dumps(dict(custom_id=str(i), **row)) for i, row in enumerate(rows))
    good, malformed, native, text = BatchProcessor("mistral/small", Person).parse_results(content)
    assert isinstance(good, BatchSuccess) and good.result == person
    assert isinstance(malformed, BatchError) and malformed.custom_id == "1"
    assert isinstance(native, BatchError) and isinstance(text, BatchError)
    assert (native.error_type, native.error_message) == ("invalid_request_error", "missing model")
    assert (text.error_type, text.error_message) == ("mistral_error", "rate limited")


def test_sdk_one_response_format_serializes_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    from mistralai import extra
    from pydantic import Field

    from instructor.batch.request import BatchRequest

    class LegacyFormat(BaseModel):
        schema_value: dict[str, str] = Field(alias="schema")

    legacy = LegacyFormat.model_validate({"schema": {"type": "object"}})
    monkeypatch.setattr(extra, "response_format_from_pydantic_model", lambda _model: legacy)
    request = BatchRequest[Person](custom_id="r", model="mistral", response_model=Person, messages=[])
    assert request.to_mistral_format()["body"]["response_format"] == {"schema": {"type": "object"}}
