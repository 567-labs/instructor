"""Batch retrieval through native SDKs and loopback HTTP, without provider calls."""

from __future__ import annotations

import json
from collections.abc import Iterator
from importlib import import_module
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from instructor.batch import BatchProcessor, BatchStatus
from instructor.batch.models import BatchError, BatchResult, BatchSuccess
from tests._http_server import QuietHandler, serve
from tests.coverage._batch import anthropic_batch, chat
from tests.v2._answers import User

pytestmark = pytest.mark.unit


class BatchEndpoint:
    def __init__(self) -> None:
        self.url = ""
        self.routes: dict[str, list[tuple[int, str, bytes]]] = {}
        self.requests: list[str] = []

    def json_states(self, path: str, *states: dict[str, Any]) -> None:
        self.routes[path] = [(200, "application/json", json.dumps(state).encode()) for state in states]

    def jsonl(self, path: str, records: list[dict[str, Any]], trailer: str = "") -> None:
        # A missing final newline must not merge records from separate files.
        body = ("\n".join(json.dumps(record) for record in records) + trailer).encode()
        self.routes[path] = [
            (200, "application/octet-stream" if path.startswith("/v1/files/") else "application/jsonl", body)
        ]


@pytest.fixture
def endpoint(monkeypatch: pytest.MonkeyPatch) -> Iterator[BatchEndpoint]:
    endpoint = BatchEndpoint()

    class Handler(QuietHandler):
        def do_GET(self) -> None:
            endpoint.requests.append(self.path)
            replies = endpoint.routes.get(self.path, [(404, "application/json", b"{}")])
            status, content_type, body = replies[0]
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
        # The local endpoint advances its scripted batch state on each request.
        monkeypatch.setattr(
            import_module("instructor.batch.providers.openai"), "time", SimpleNamespace(sleep=lambda _seconds: None)
        )
        yield endpoint


def openai_batch(completed: int, failed: int, output_file: str | None, error_file: str | None) -> dict[str, Any]:
    from tests.coverage._openai import batch

    counts = completed + failed, completed, failed
    files = dict(input_file_id="file-input", output_file_id=output_file, error_file_id=error_file)
    job = batch("completed", id=_ID, counts=counts, created_at=1, completed_at=2, **files)
    return job.model_dump(exclude_unset=True)


_ID = "batch-local"
_JOB = f"/batches/{_ID}"
_OK = "/files/output/content"
_ERR = "/files/error/content"
_SUCCESS = BatchSuccess(custom_id="success", result=User(name="Ada"))
_ROW = dict(custom_id=_SUCCESS.custom_id, **chat(role="assistant", content='{"name":"Ada"}'))


@pytest.fixture(params=["memory", "file", "iterator"])
def retrieve(request, tmp_path: Path, endpoint: BatchEndpoint):
    def fetch(provider: str = "openai") -> list[BatchResult]:
        batch = BatchProcessor(f"{provider}/local", User)
        if request.param == "memory":
            return batch.get_results(_ID)
        path = tmp_path / "batch.jsonl"
        if request.param == "iterator":
            rows = batch.iter_results(_ID, str(path))
            assert not endpoint.requests and not path.exists()
            results = list(rows)
        else:
            results = batch.get_results(_ID, str(path))
        assert results == batch.parse_results(path.read_text(encoding="utf-8"))
        return results

    return fetch


def test_list_openai_jobs_keeps_nullable_fields(endpoint: BatchEndpoint):
    completed = openai_batch(1, 0, "output", None)
    pending = {**completed, "id": "pending", "status": "validating", "request_counts": None, "metadata": None}
    completed["metadata"] = {"source": "example"}
    path = "/batches?limit=10"
    endpoint.json_states(
        path, dict(object="list", data=[pending, completed], has_more=False, first_id="pending", last_id=_ID)
    )
    jobs = BatchProcessor("openai/local", User).list_batches()
    assert [(j.id, j.status, j.request_counts.total, j.metadata) for j in jobs] == [
        ("pending", BatchStatus.PENDING, None, {}),
        (_ID, BatchStatus.COMPLETED, 1, {"source": "example"}),
    ]
    assert endpoint.requests == [path]


def openai_errors() -> Iterator[BatchError]:
    detail = dict(code="invalid_parameter", message="Bad input")

    def body(error):
        return dict(error=None, response=dict(status_code=400, request_id="req", body={"error": error}))

    missing = ("extraction_error", "Unknown error")
    for ref, envelope, kind, message in [
        ("b", dict(response=None, error=dict(detail, code="batch_request_error")), "batch_request_error", "Bad input"),
        ("a", body(dict(detail, type="invalid_request_error")), "invalid_request_error", "Bad input"),
        ("c", body(detail), "invalid_parameter", "Bad input"),
        ("top", dict(response=None, error="oops"), "openai_error", "oops"),
        ("list", dict(response=None, error=["malformed"]), *missing),
        ("bad", dict(response="malformed", error=None), *missing),
        ("empty", dict(response={"body": []}, error=None), *missing),
        ("str", body("oops"), "openai_error", "oops"),
        ("dict", body({}), "openai_error", "Unknown OpenAI error"),
        ("param", dict(response=None, error={"param": "model"}), "openai_error", "Unknown OpenAI error"),
    ]:
        row = dict(id=f"batch_req_{ref}", custom_id=ref, **envelope)
        yield BatchError(custom_id=ref, error_type=kind, error_message=message, raw_data=row)


@pytest.mark.parametrize(
    "files,counts,late",
    [
        *product(("output", "error", "both"), ("known", "missing", "null"), [None]),
        ("both", "known", "output"),
        ("both", "known", "error"),
        ("both", "null", "both"),
    ],
)
def test_openai_fetches_available_files_in_order(endpoint, retrieve, files, counts, late):
    errors = list(openai_errors())
    job, expected, paths = {
        "output": ((1, 0, "output", None), [_SUCCESS], [_OK]),
        "error": ((0, len(errors), None, "error"), errors, [_ERR]),
        "both": ((1, len(errors), "output", "error"), [_SUCCESS, *errors], [_OK, _ERR]),
    }[files]
    ready = openai_batch(*job)
    if counts == "missing":
        del ready["request_counts"]
    elif counts == "null":
        ready["request_counts"] = None
    missing = {f"{key}_file_id": None for key in ("output", "error") if late in (key, "both")}
    endpoint.json_states(_JOB, {**ready, **missing}, ready)
    endpoint.jsonl(_OK, [_ROW])
    endpoint.jsonl(_ERR, [e.raw_data for e in errors])
    assert retrieve() == expected
    assert endpoint.requests == [_JOB] * (2 if late else 1) + paths


@pytest.mark.parametrize("provider", ["openai", "mistral"])
@pytest.mark.parametrize("size,end", [(0, ""), (2, ""), (2, "\n\n")], ids=["empty", "no-newline", "trailing-newlines"])
def test_shared_file_is_fetched_once_per_operation(endpoint, retrieve, monkeypatch, provider, size, end):
    if provider == "mistral":
        pytest.importorskip("mistralai")
        from instructor.batch.providers import mistral

        sdk = mistral._load_mistral_client_type()
        assert sdk is not None
        monkeypatch.setattr(mistral.MistralProvider, "_client", lambda _: sdk(api_key="local", server_url=endpoint.url))
        job, file = f"/v1/batch/jobs/{_ID}", "/v1" + _OK
        state: dict[str, Any] = dict(id=_ID, model="local", endpoint="/v1/chat/completions", created_at=1)
        state.update(object="batch", status="SUCCESS", input_files=["input"], output_file="output", errors=[])
        state.update(total_requests=2, completed_requests=2, succeeded_requests=1, failed_requests=1)
    else:
        job, file = _JOB, _OK
        state = openai_batch(1, 1, "output", "output")
    endpoint.json_states(job, state)
    error = next(openai_errors())
    endpoint.jsonl(file, [_ROW, error.raw_data][:size], end)
    assert retrieve(provider) == [_SUCCESS, error][:size]
    assert endpoint.requests == [job, file]


def test_all_failed_anthropic_rows_preserve_native_errors(endpoint: BatchEndpoint, retrieve):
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
    state = anthropic_batch(_ID, succeeded=0, errored=2).model_dump(mode="json")
    endpoint.json_states(job, dict(state, results_url=endpoint.url + path))
    endpoint.jsonl(path, records)
    assert retrieve("anthropic") == errors
    assert endpoint.requests.count(path) == 1


def test_list_anthropic_batches_preserves_cancellation_status(endpoint: BatchEndpoint) -> None:
    pytest.importorskip("anthropic")
    batch = anthropic_batch("msgbatch-canceling", "canceling", succeeded=1, processing=2).model_dump(mode="json")
    batch["results_url"] = None
    path = "/v1/messages/batches?limit=10"
    endpoint.json_states(path, {"data": [batch], "has_more": False, "first_id": batch["id"], "last_id": batch["id"]})

    jobs = BatchProcessor("anthropic/local", User).list_batches()

    assert len(jobs) == 1
    assert jobs[0].id == "msgbatch-canceling"
    assert jobs[0].status is BatchStatus.CANCELLED
    assert jobs[0].raw_status == "canceling"
    assert jobs[0].timestamps.cancelled_at is not None
    assert jobs[0].request_counts.total == 3
    assert endpoint.requests == [path]
