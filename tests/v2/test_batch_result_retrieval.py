"""Batch retrieval through native SDKs and loopback HTTP, without provider calls."""

from __future__ import annotations

import json
from collections.abc import Iterator
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from instructor.batch import BatchProcessor, BatchStatus
from instructor.batch.models import BatchError, BatchResult, BatchSuccess
from tests._http_server import QuietHandler, serve
from tests.coverage._batch import chat
from tests.coverage.client_cleanup import clear_proxy_environment

pytestmark = pytest.mark.unit


class Person(BaseModel):
    name: str


class BatchEndpoint:
    def __init__(self) -> None:
        self.url = ""
        self.routes: dict[str, list[tuple[str, bytes]]] = {}
        self.requests: list[str] = []

    def json_states(self, path: str, *states: dict[str, Any]) -> None:
        self.routes[path] = [("application/json", json.dumps(state).encode()) for state in states]

    def jsonl(self, path: str, records: list[dict[str, Any]], trailer: str = "") -> None:
        # A missing final newline must not merge records from separate files.
        body = ("\n".join(json.dumps(record) for record in records) + trailer).encode()
        self.routes[path] = [("application/jsonl", body)]


@pytest.fixture
def endpoint(monkeypatch: pytest.MonkeyPatch) -> Iterator[BatchEndpoint]:
    endpoint = BatchEndpoint()

    class Handler(QuietHandler):
        def do_GET(self) -> None:
            endpoint.requests.append(self.path)
            replies = endpoint.routes.get(self.path)
            if replies is None:
                status, content_type, body = 404, "application/json", b"{}"
            else:
                status = 200
                content_type, body = replies[0]
                if len(replies) > 1:
                    replies.pop(0)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with serve(Handler) as url:
        endpoint.url = url
        for provider in ("OPENAI", "ANTHROPIC"):
            monkeypatch.setenv(f"{provider}_API_KEY", "local-only-batch-test")
            monkeypatch.setenv(f"{provider}_BASE_URL", endpoint.url)
        clear_proxy_environment(monkeypatch)
        monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
        # The local endpoint advances its scripted batch state on each request.
        monkeypatch.setattr(
            import_module("instructor.batch.providers.openai"), "time", SimpleNamespace(sleep=lambda _seconds: None)
        )
        yield endpoint


def openai_batch(completed: int, failed: int, output_file: str | None, error_file: str | None) -> dict[str, Any]:
    return {
        "id": "batch-local",
        "object": "batch",
        "endpoint": "/v1/chat/completions",
        "input_file_id": "file-input",
        "completion_window": "24h",
        "created_at": 1,
        "completed_at": 2,
        "status": "completed",
        "request_counts": {"total": completed + failed, "completed": completed, "failed": failed},
        "output_file_id": output_file,
        "error_file_id": error_file,
    }


_ID = "batch-local"
_JOB = f"/batches/{_ID}"
_OK = "/files/output/content"
_ERR = "/files/error/content"
_SUCCESS = BatchSuccess(custom_id="success", result=Person(name="Ada"))


def openai_success() -> dict[str, Any]:
    return dict(custom_id=_SUCCESS.custom_id, **chat(role="assistant", content='{"name":"Ada"}'))


def failure(ref: str, shape: str) -> BatchError:
    message = f"Invalid request for {ref}"
    row: dict[str, Any] = dict(id=f"batch_req_{ref}", custom_id=ref)
    if shape == "top-level":
        kind = "batch_request_error"
        row.update(response=None, error=dict(code=kind, message=message))
    else:
        error = dict(code="invalid_parameter", message=message)
        if shape == "body-type":
            error["type"] = "invalid_request_error"
        kind = error.get("type", error["code"])
        row.update(error=None, response=dict(status_code=400, request_id=f"req_{ref}", body={"error": error}))
    return BatchError(custom_id=ref, error_type=kind, error_message=message, raw_data=row)


def record(error: BatchError) -> dict[str, Any]:
    assert error.raw_data is not None
    return error.raw_data


def retrieve(path: Path, provider: str = "openai") -> list[BatchResult]:
    processor = BatchProcessor(f"{provider}/local", Person)
    target = path / "batch.jsonl"
    results = processor.get_results(_ID, file_path=str(target))
    assert processor.parse_results(target.read_text(encoding="utf-8")) == results
    return results


def test_list_openai_jobs_keeps_nullable_fields(endpoint: BatchEndpoint):
    completed = openai_batch(1, 0, "output", None)
    pending = {**completed, "id": "pending", "status": "validating", "request_counts": None, "metadata": None}
    completed["metadata"] = {"source": "example"}
    path = "/batches?limit=10"
    endpoint.json_states(
        path, dict(object="list", data=[pending, completed], has_more=False, first_id="pending", last_id=_ID)
    )
    jobs = BatchProcessor("openai/local", Person).list_batches()
    assert [(j.id, j.status, j.request_counts.total, j.metadata) for j in jobs] == [
        ("pending", BatchStatus.PENDING, None, {}),
        (_ID, BatchStatus.COMPLETED, 1, {"source": "example"}),
    ]
    assert endpoint.requests == [path]


@pytest.mark.parametrize("late", ["neither", "output", "error", "both"])
def test_delayed_files_are_joined_in_order(endpoint: BatchEndpoint, tmp_path: Path, late):
    errors = [failure(tag, tag) for tag in ("top-level", "body-type", "body-code")]
    ready = openai_batch(1, len(errors), "output", "error")
    if late == "both":
        ready["request_counts"] = None
    missing = {f"{key}_file_id": None for key in ("output", "error") if late in (key, "both")}
    endpoint.json_states(_JOB, {**ready, **missing}, ready)
    endpoint.jsonl(_OK, [openai_success()])
    endpoint.jsonl(_ERR, [record(e) for e in errors])
    assert retrieve(tmp_path) == [_SUCCESS, *errors]
    assert endpoint.requests == [_JOB] * bool(missing) + [_JOB, _OK, _ERR] * 2


@pytest.mark.parametrize("counts", ["missing", "null"])
@pytest.mark.parametrize("output,error", [("output", None), (None, "error"), ("output", "error")])
def test_unknown_counts_use_available_files(endpoint: BatchEndpoint, tmp_path: Path, counts, output, error):
    state = openai_batch(int(bool(output)), int(bool(error)), output, error)
    if counts == "missing":
        del state["request_counts"]
    else:
        state["request_counts"] = None
    endpoint.json_states(_JOB, state)
    bad = failure("error", "top-level")
    endpoint.jsonl(_OK, [openai_success()])
    endpoint.jsonl(_ERR, [record(bad)])
    expected = ([_SUCCESS] if output else []) + ([bad] if error else [])
    assert retrieve(tmp_path) == expected
    assert endpoint.requests == ([_JOB] + ([_OK] if output else []) + ([_ERR] if error else [])) * 2


@pytest.mark.parametrize("contents", ["empty", "no-newline", "trailing-newlines"])
def test_shared_file_is_fetched_once_per_operation(endpoint: BatchEndpoint, tmp_path: Path, contents):
    endpoint.json_states(_JOB, openai_batch(1, 1, "output", "output"))
    bad = failure("shared", "body-code")
    records = [] if contents == "empty" else [openai_success(), record(bad)]
    endpoint.jsonl(_OK, records, trailer="\n\n" if contents == "trailing-newlines" else "")
    expected = [_SUCCESS, bad] if records else []
    assert retrieve(tmp_path) == expected
    assert endpoint.requests == [_JOB, _OK] * 2
    endpoint.requests.clear()

    batch = BatchProcessor("openai/local", Person)
    path = tmp_path / "snapshot.jsonl"
    rows = batch.iter_results(_ID, str(path))
    assert endpoint.requests == [] and not path.exists()
    assert list(rows) == batch.parse_results(path.read_text(encoding="utf-8")) == expected
    assert endpoint.requests == [_JOB, _OK]


def test_all_failed_openai_rows_preserve_ids_order_and_raw_details(endpoint: BatchEndpoint, tmp_path: Path):
    errors = [failure("b", "top-level"), failure("a", "body-type")]
    for i, (envelope, kind, message) in enumerate(
        [
            (dict(response=None, error="message"), "openai_error", "message"),
            (dict(response=None, error=["malformed"]), "extraction_error", "Unknown error"),
            (dict(response="malformed", error=None), "extraction_error", "Unknown error"),
            (dict(response={"body": []}, error=None), "extraction_error", "Unknown error"),
            (dict(response={"body": {"error": "message"}}, error=None), "openai_error", "message"),
            (dict(response={"body": {"error": {}}}, error=None), "openai_error", "Unknown OpenAI error"),
            (dict(response=None, error={"param": "model"}), "openai_error", "Unknown OpenAI error"),
        ]
    ):
        row = {"custom_id": str(i), **envelope}
        errors.append(BatchError(custom_id=str(i), error_type=kind, error_message=message, raw_data=row))
    endpoint.json_states(_JOB, openai_batch(0, len(errors), None, "error"))
    endpoint.jsonl(_ERR, [record(e) for e in errors])
    assert retrieve(tmp_path) == errors
    assert endpoint.requests == [_JOB, _ERR] * 2


def test_all_failed_anthropic_rows_preserve_native_errors(endpoint: BatchEndpoint, tmp_path: Path):
    sdk = pytest.importorskip("anthropic.types.messages")
    job = f"/v1/messages/batches/{_ID}"
    path = job + "/results"
    errors, records = [], []
    for ref in ("b", "a"):
        kind, message = "invalid_request_error", f"Invalid {ref}"
        err = dict(type="error", error=dict(type=kind, message=message))
        row = dict(custom_id=ref, result=dict(type="errored", error=err))
        raw = sdk.MessageBatchIndividualResponse.model_validate(row).model_dump(mode="json")
        records.append(row)
        errors.append(BatchError(custom_id=ref, error_type=kind, error_message=message, raw_data=raw))
    state = dict(
        id=_ID,
        type="message_batch",
        processing_status="ended",
        created_at="2026-01-01T00:00:00Z",
        ended_at="2026-01-01T00:01:00Z",
        expires_at="2026-01-02T00:00:00Z",
        request_counts=dict(processing=0, succeeded=0, errored=2, canceled=0, expired=0),
        results_url=endpoint.url + path,
    )
    endpoint.json_states(job, state)
    endpoint.jsonl(path, records)
    assert retrieve(tmp_path, "anthropic") == errors
    assert endpoint.requests.count(path) == 2


def test_list_anthropic_batches_preserves_cancellation_status(endpoint: BatchEndpoint) -> None:
    pytest.importorskip("anthropic")
    batch = {
        "id": "msgbatch-canceling",
        "type": "message_batch",
        "processing_status": "canceling",
        "created_at": "2026-10-24T00:00:00Z",
        "expires_at": "2026-10-25T00:00:00Z",
        "ended_at": None,
        "cancel_initiated_at": "2026-10-24T00:00:10Z",
        "results_url": None,
        "request_counts": {"processing": 2, "succeeded": 1, "errored": 0, "canceled": 0, "expired": 0},
    }
    path = "/v1/messages/batches?limit=10"
    endpoint.json_states(path, {"data": [batch], "has_more": False, "first_id": batch["id"], "last_id": batch["id"]})

    jobs = BatchProcessor("anthropic/local", Person).list_batches()

    assert len(jobs) == 1
    assert jobs[0].id == "msgbatch-canceling"
    assert jobs[0].status is BatchStatus.CANCELLED
    assert jobs[0].raw_status == "canceling"
    assert jobs[0].timestamps.cancelled_at is not None
    assert jobs[0].request_counts.total == 3
    assert endpoint.requests == [path]
