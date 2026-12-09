"""Behavior tests for the Google batch provider.

Covers both google-genai backends (Gemini Developer API and Vertex AI), the
request/result contracts and job-status normalization, without contacting the
API. The Vertex AI result lines are trimmed copies of a real job's output.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from instructor.batch import BatchError, BatchProcessor, BatchSuccess
from instructor.batch.models import BatchJobInfo, BatchStatus
from instructor.batch.providers.google import GoogleProvider
from instructor.batch.request import BatchRequest, _inline_schema_refs

types = pytest.importorskip("google.genai.types")

pytestmark = pytest.mark.unit

JOB_NAME = "projects/1/locations/eu/batchPredictionJobs/123"


class Person(BaseModel):
    name: str
    age: int


class Track(BaseModel):
    title: str
    composer: str | None = None


class Page(BaseModel):
    tracks: list[Track]
    ids: dict[str, str]


class Node(BaseModel):
    children: list[Node]


# --- fakes -----------------------------------------------------------------


def make_job(
    state: str = "JOB_STATE_SUCCEEDED",
    *,
    file_name: str | None = None,
    gcs_uri: str | None = None,
    **overrides: Any,
) -> types.BatchJob:
    data: dict[str, Any] = {
        "name": JOB_NAME,
        "display_name": "Instructor batch job",
        "state": state,
        "create_time": "2026-12-08T15:23:42Z",
        "start_time": "2026-12-08T15:25:13Z",
        "end_time": "2026-12-08T15:28:14Z",
        "model": "publishers/google/models/gemini-3.5-flash-lite",
        "completion_stats": {"successful_count": 6, "failed_count": 1},
        "dest": {"file_name": file_name, "gcs_uri": gcs_uri},
    }
    data.update(overrides)
    return types.BatchJob.model_validate(data)


class FakeFiles:
    def __init__(self, downloads: dict[str, bytes] | None = None) -> None:
        self.downloads = downloads or {}
        self.uploaded: list[tuple[bytes, Any]] = []

    def upload(self, *, file: Any, config: Any) -> types.File:
        self.uploaded.append((file.read(), config))
        return types.File(name="files/input-123")

    def download(self, *, file: str) -> bytes | None:
        return self.downloads.get(file)


class FakeBatches:
    def __init__(self, job: types.BatchJob | None = None) -> None:
        self.job = job or make_job(file_name="files/output-123")
        self.created: dict[str, Any] | None = None
        self.cancelled: list[str] = []
        self.list_config: Any = None
        self.jobs: list[types.BatchJob] = []

    def create(self, *, model: str, src: Any, config: Any) -> types.BatchJob:
        self.created = {"model": model, "src": src, "config": config}
        return make_job("JOB_STATE_PENDING")

    def get(self, *, name: str) -> types.BatchJob:
        assert name == JOB_NAME
        return self.job

    def cancel(self, *, name: str) -> None:
        self.cancelled.append(name)
        self.job = make_job("JOB_STATE_CANCELLING")

    def delete(self, *, name: str) -> types.DeleteResourceJob:
        return types.DeleteResourceJob(name=name, done=True)

    def list(self, *, config: Any) -> Any:
        self.list_config = config
        return iter(self.jobs)


class FakeClient:
    def __init__(
        self,
        *,
        vertexai: bool = False,
        job: types.BatchJob | None = None,
        downloads: dict[str, bytes] | None = None,
    ) -> None:
        self.vertexai = vertexai
        self.files = FakeFiles(downloads)
        self.batches = FakeBatches(job)


class FakeBlob:
    def __init__(self, name: str, data: bytes = b"") -> None:
        self.name = name
        self.data = data
        self.content_type: str | None = None

    def upload_from_string(self, data: bytes, content_type: str) -> None:
        self.data = data
        self.content_type = content_type

    def download_as_bytes(self) -> bytes:
        return self.data


class FakeBucket:
    def __init__(self, storage: FakeStorage, name: str) -> None:
        self.storage = storage
        self.name = name

    def blob(self, path: str) -> FakeBlob:
        blob = FakeBlob(path)
        self.storage.blobs[(self.name, path)] = blob
        return blob


class FakeStorage:
    def __init__(self, blobs: dict[str, bytes] | None = None) -> None:
        self.blobs: dict[tuple[str, str], FakeBlob] = {}
        for uri, data in (blobs or {}).items():
            bucket, _, path = uri[len("gs://") :].partition("/")
            self.blobs[(bucket, path)] = FakeBlob(path, data)
        self.listed: list[tuple[str, str]] = []

    def bucket(self, name: str) -> FakeBucket:
        return FakeBucket(self, name)

    def list_blobs(self, bucket: str, prefix: str) -> list[FakeBlob]:
        self.listed.append((bucket, prefix))
        # Listing order is not guaranteed; return newest-looking names first
        return sorted(
            (
                blob
                for (blob_bucket, path), blob in self.blobs.items()
                if blob_bucket == bucket and path.startswith(prefix)
            ),
            key=lambda blob: blob.name,
            reverse=True,
        )


def vertex_provider(
    job: types.BatchJob | None = None, blobs: dict[str, bytes] | None = None
) -> tuple[GoogleProvider, FakeClient, FakeStorage]:
    client = FakeClient(vertexai=True, job=job)
    storage = FakeStorage(blobs)
    return GoogleProvider(client=client, storage_client=storage), client, storage


# --- request format --------------------------------------------------------


def google_line(request: BatchRequest[Any]) -> dict[str, Any]:
    buffer = io.BytesIO()
    request.save_to_file(buffer, "google")
    return json.loads(buffer.getvalue())


def test_request_format_maps_roles_and_system_messages() -> None:
    line = google_line(
        BatchRequest[Person](
            custom_id="page-1",
            messages=[
                {"role": "system", "content": "Extract people."},
                {"role": "user", "content": "Alice is 30"},
                {"role": "assistant", "content": '{"name": "Alice", "age": 30}'},
                {"role": "system", "content": [{"type": "text", "text": "Be terse."}]},
                {"role": "user", "content": [{"type": "text", "text": "And Bob?"}]},
            ],
            response_model=Person,
            model="gemini-3.5-flash-lite",
            max_tokens=200,
            temperature=0.2,
        )
    )

    assert line["key"] == "page-1"
    request = line["request"]
    assert "model" not in request
    assert request["systemInstruction"] == {
        "parts": [{"text": "Extract people."}, {"text": "Be terse."}]
    }
    assert request["contents"] == [
        {"role": "user", "parts": [{"text": "Alice is 30"}]},
        {"role": "model", "parts": [{"text": '{"name": "Alice", "age": 30}'}]},
        {"role": "user", "parts": [{"text": "And Bob?"}]},
    ]
    config = request["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert config["responseJsonSchema"] == Person.model_json_schema()
    assert config["maxOutputTokens"] == 200
    assert config["temperature"] == 0.2


def test_request_format_omits_unset_options() -> None:
    line = google_line(
        BatchRequest[Person](
            custom_id="r",
            messages=[{"role": "user", "content": "Alice is 30"}],
            response_model=Person,
            model="gemini-3.5-flash-lite",
            max_tokens=None,
            temperature=None,
        )
    )

    config = line["request"]["generationConfig"]
    assert "maxOutputTokens" not in config
    assert "temperature" not in config
    assert "systemInstruction" not in line["request"]


def test_request_format_inlines_schema_references() -> None:
    line = google_line(
        BatchRequest[Page](
            custom_id="r",
            messages=[{"role": "user", "content": "cue sheet"}],
            response_model=Page,
            model="gemini-3.5-flash-lite",
        )
    )

    schema = line["request"]["generationConfig"]["responseJsonSchema"]
    # Vertex AI loads input through BigQuery, which rejects "$" in field names
    assert "$" not in json.dumps(schema)
    track = schema["properties"]["tracks"]["items"]
    assert track["properties"]["composer"]["anyOf"] == [
        {"type": "string"},
        {"type": "null"},
    ]
    assert schema["properties"]["ids"]["additionalProperties"] == {"type": "string"}


def test_request_format_rejects_recursive_models() -> None:
    request = BatchRequest[Node](
        custom_id="r",
        messages=[{"role": "user", "content": "tree"}],
        response_model=Node,
        model="gemini-3.5-flash-lite",
    )

    with pytest.raises(ValueError, match="recursive models"):
        request.to_google_format()


def test_request_format_rejects_unresolvable_schema_references() -> None:
    schema = {"properties": {"a": {"$ref": "#/definitions/A"}}}

    with pytest.raises(ValueError, match="Cannot resolve schema reference"):
        _inline_schema_refs(schema)


def test_request_format_sends_data_uri_images_inline() -> None:
    line = google_line(
        BatchRequest[Person](
            custom_id="r",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Who is this?"},
                        "Answer briefly.",
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,aGVsbG8="},
                        },
                    ],
                }
            ],
            response_model=Person,
            model="gemini-3.5-flash-lite",
        )
    )

    assert line["request"]["contents"][0]["parts"] == [
        {"text": "Who is this?"},
        {"text": "Answer briefly."},
        {"inlineData": {"mimeType": "image/png", "data": "aGVsbG8="}},
    ]


@pytest.mark.parametrize(
    "messages, match",
    [
        (
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/a.png"},
                        }
                    ],
                }
            ],
            "base64 data URIs",
        ),
        (
            [{"role": "user", "content": [{"type": "input_audio"}]}],
            "Unsupported content part",
        ),
        ([{"role": "tool", "content": "x"}], "Unsupported role"),
        ([{"role": "system", "content": "x"}], "at least one user message"),
        ([{"role": "user", "content": None}], "Unsupported message content"),
    ],
)
def test_request_format_rejects_unsupported_messages(
    messages: list[dict[str, Any]], match: str
) -> None:
    request = BatchRequest[Person](
        custom_id="r",
        messages=messages,
        response_model=Person,
        model="gemini-3.5-flash-lite",
    )

    with pytest.raises(ValueError, match=match):
        request.to_google_format()


# --- client ----------------------------------------------------------------


def hide_module(monkeypatch: pytest.MonkeyPatch, parent: str, name: str) -> None:
    """Make ``from <parent> import <name>`` raise ImportError"""
    monkeypatch.delattr(sys.modules[parent], name, raising=False)
    monkeypatch.setitem(sys.modules, f"{parent}.{name}", None)


def test_missing_sdk_raises_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    hide_module(monkeypatch, "google", "genai")

    with pytest.raises(RuntimeError, match=r"instructor\[google-genai\]"):
        GoogleProvider().get_status(JOB_NAME)


def test_default_client_comes_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google import genai

    monkeypatch.setattr(genai, "Client", FakeClient)

    assert GoogleProvider().get_status(JOB_NAME)["id"] == JOB_NAME


def test_missing_storage_sdk_raises_install_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("google.cloud.storage")

    hide_module(monkeypatch, "google.cloud", "storage")
    provider = GoogleProvider(client=FakeClient(vertexai=True))

    with pytest.raises(RuntimeError, match="google-cloud-storage"):
        provider.submit_batch(
            io.BytesIO(b"{}\n"), model="gemini", gcs_uri="gs://bucket/prefix"
        )


def test_storage_client_reuses_the_genai_project_and_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage_module = pytest.importorskip("google.cloud.storage")
    created: dict[str, Any] = {}
    fake_storage = FakeStorage()

    def make_storage(**kwargs: Any) -> FakeStorage:
        created.update(kwargs)
        return fake_storage

    monkeypatch.setattr(storage_module, "Client", make_storage)
    client = FakeClient(vertexai=True)
    credentials = object()
    client._api_client = type(  # type: ignore[attr-defined]
        "ApiClient", (), {"project": "my-project", "_credentials": credentials}
    )()

    GoogleProvider(client=client).submit_batch(
        io.BytesIO(b"{}\n"), model="gemini", gcs_uri="gs://bucket/prefix"
    )

    assert created == {"project": "my-project", "credentials": credentials}
    assert fake_storage.blobs


# --- submit ----------------------------------------------------------------


def test_submit_uploads_to_the_files_api(tmp_path: Path) -> None:
    client = FakeClient()
    path = tmp_path / "batch.jsonl"
    path.write_bytes(b'{"key": "r", "request": {}}\n')

    batch_id = GoogleProvider(client=client).submit_batch(
        str(path),
        metadata={"description": "Cue sheets", "owner": "team"},
        model="gemini-3.5-flash-lite",
    )

    assert batch_id == JOB_NAME
    content, upload_config = client.files.uploaded[0]
    assert content == b'{"key": "r", "request": {}}\n'
    assert upload_config.mime_type == "jsonl"
    created = client.batches.created
    assert created is not None
    assert created["model"] == "gemini-3.5-flash-lite"
    assert created["src"] == "files/input-123"
    assert created["config"].display_name == "Cue sheets"
    assert created["config"].dest is None


def test_submit_accepts_a_buffer_and_display_name() -> None:
    client = FakeClient()

    GoogleProvider(client=client).submit_batch(
        io.BytesIO(b"{}\n"), model="gemini", display_name="nightly"
    )

    assert client.files.uploaded[0][0] == b"{}\n"
    assert client.batches.created is not None
    assert client.batches.created["config"].display_name == "nightly"


def test_submit_uploads_to_cloud_storage_on_vertex() -> None:
    provider, client, storage = vertex_provider()

    provider.submit_batch(
        io.BytesIO(b'{"key": "r"}\n'),
        model="gemini-3.5-flash-lite",
        gcs_uri="gs://bucket/batches/",
    )

    [(bucket, path)] = storage.blobs
    assert bucket == "bucket"
    assert path.startswith("batches/") and path.endswith("/input.jsonl")
    blob = storage.blobs[(bucket, path)]
    assert blob.data == b'{"key": "r"}\n'
    assert blob.content_type == "application/jsonl"
    created = client.batches.created
    assert created is not None
    folder = path.removesuffix("/input.jsonl")
    assert created["src"] == f"gs://bucket/{path}"
    assert created["config"].dest == f"gs://bucket/{folder}/output/"
    assert client.files.uploaded == []


def test_submit_reads_the_cloud_storage_location_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INSTRUCTOR_BATCH_GCS_URI", "gs://env-bucket")
    provider, _, storage = vertex_provider()

    provider.submit_batch(io.BytesIO(b"{}\n"), model="gemini")

    [(bucket, _path)] = storage.blobs
    assert bucket == "env-bucket"


def test_submit_on_vertex_requires_a_cloud_storage_location(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("INSTRUCTOR_BATCH_GCS_URI", raising=False)
    provider, client, _ = vertex_provider()

    with pytest.raises(ValueError, match="INSTRUCTOR_BATCH_GCS_URI"):
        provider.submit_batch(io.BytesIO(b"{}\n"), model="gemini")
    assert client.batches.created is None


@pytest.mark.parametrize(
    "gcs_uri", ["bucket/prefix", "gs://", "gs:///prefix", "s3://bucket"]
)
def test_submit_rejects_invalid_cloud_storage_uris(gcs_uri: str) -> None:
    provider, _, _ = vertex_provider()

    with pytest.raises(ValueError):
        provider.submit_batch(io.BytesIO(b"{}\n"), model="gemini", gcs_uri=gcs_uri)


def test_submit_requires_a_model() -> None:
    with pytest.raises(ValueError, match="require a model"):
        GoogleProvider(client=FakeClient()).submit_batch(io.BytesIO(b"{}\n"))


def test_submit_rejects_unsupported_input() -> None:
    with pytest.raises(ValueError, match="Unsupported file_path_or_buffer"):
        GoogleProvider(client=FakeClient()).submit_batch(
            b"{}",  # type: ignore[arg-type]
            model="gemini",
        )


def test_submit_wraps_sdk_failures() -> None:
    client = FakeClient()

    def fail(**_: Any) -> None:
        raise ConnectionError("network down")

    client.batches.create = fail  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="network down") as excinfo:
        GoogleProvider(client=client).submit_batch(io.BytesIO(b"{}\n"), model="g")
    assert isinstance(excinfo.value.__cause__, ConnectionError)


def test_processor_passes_its_model_to_the_job() -> None:
    client = FakeClient()
    processor: BatchProcessor[Person] = BatchProcessor(
        "google/gemini-3.5-flash-lite", Person
    )
    processor.provider = GoogleProvider(client=client)

    processor.submit_batch(io.BytesIO(b"{}\n"))

    assert client.batches.created is not None
    assert client.batches.created["model"] == "gemini-3.5-flash-lite"
    assert client.batches.created["config"].display_name == "Instructor batch job"


# --- status and job operations ---------------------------------------------


def test_get_status_returns_the_plain_state_name() -> None:
    client = FakeClient(job=make_job("JOB_STATE_RUNNING"))

    status = GoogleProvider(client=client).get_status(JOB_NAME)

    assert status["status"] == "JOB_STATE_RUNNING"
    assert type(status["status"]) is str
    assert status["id"] == JOB_NAME
    assert status["request_counts"] == {"total": 7, "succeeded": 6, "failed": 1}


def test_get_status_without_completion_stats() -> None:
    client = FakeClient(job=make_job("JOB_STATE_PENDING", completion_stats=None))

    status = GoogleProvider(client=client).get_status(JOB_NAME)

    assert status["request_counts"] == {
        "total": None,
        "succeeded": None,
        "failed": None,
    }


def test_cancel_batch_returns_the_updated_job() -> None:
    client = FakeClient(job=make_job("JOB_STATE_RUNNING"))

    result = GoogleProvider(client=client).cancel_batch(JOB_NAME)

    assert client.batches.cancelled == [JOB_NAME]
    assert result["state"] == "JOB_STATE_CANCELLING"


def test_delete_batch_returns_the_operation() -> None:
    result = GoogleProvider(client=FakeClient()).delete_batch(JOB_NAME)

    assert result["name"] == JOB_NAME
    assert result["done"] is True


def test_list_batches_normalizes_and_limits() -> None:
    client = FakeClient()
    client.batches.jobs = [make_job("JOB_STATE_RUNNING")] * 5

    jobs = GoogleProvider(client=client).list_batches(limit=2)

    assert client.batches.list_config == {"page_size": 2}
    assert len(jobs) == 2
    assert jobs[0].provider == "google"
    assert jobs[0].status == BatchStatus.PROCESSING


def test_job_operations_wrap_sdk_failures() -> None:
    client = FakeClient()

    def fail(**_: Any) -> None:
        raise ConnectionError("network down")

    client.batches.get = fail  # type: ignore[method-assign]
    client.batches.delete = fail  # type: ignore[method-assign]
    client.batches.list = fail  # type: ignore[method-assign]
    provider = GoogleProvider(client=client)

    for call in (
        provider.get_status,
        provider.cancel_batch,
        provider.retrieve_results,
        provider.delete_batch,
    ):
        with pytest.raises(RuntimeError, match="network down"):
            call(JOB_NAME)
    with pytest.raises(RuntimeError, match="network down"):
        provider.list_batches()


# --- results ---------------------------------------------------------------


def test_retrieve_results_downloads_the_gemini_api_output_file() -> None:
    client = FakeClient(downloads={"files/output-123": b'{"key": "r"}\n'})

    content = GoogleProvider(client=client).retrieve_results(JOB_NAME)

    assert content == '{"key": "r"}\n'


def test_retrieve_results_concatenates_every_vertex_output_file() -> None:
    output = "gs://bucket/batches/abc/output/"
    job = make_job(gcs_uri=output)
    provider, _, storage = vertex_provider(
        job,
        blobs={
            "gs://bucket/batches/abc/input.jsonl": b'{"key": "input"}\n',
            f"{output}prediction-model-1/predictions.jsonl": b'{"key": "a"}',
            f"{output}prediction-model-2/predictions.jsonl": b'{"key": "b"}\n',
            f"{output}prediction-model-2/_SUCCESS": b"",
        },
    )

    content = provider.retrieve_results(JOB_NAME)

    assert content == '{"key": "a"}\n{"key": "b"}\n'
    assert storage.listed == [("bucket", "batches/abc/output/")]


def test_retrieve_results_prefers_the_reported_output_directory() -> None:
    job = make_job(
        gcs_uri="gs://bucket/out/",
        output_info={"gcs_output_directory": "gs://bucket/out/prediction-model-1"},
    )
    provider, _, storage = vertex_provider(
        job, blobs={"gs://bucket/out/prediction-model-1/predictions.jsonl": b"{}\n"}
    )

    provider.retrieve_results(JOB_NAME)

    assert storage.listed == [("bucket", "out/prediction-model-1/")]


def test_retrieve_results_requires_vertex_output_files() -> None:
    provider, _, _ = vertex_provider(make_job(gcs_uri="gs://bucket/out/"))

    with pytest.raises(RuntimeError, match="No result files"):
        provider.retrieve_results(JOB_NAME)


@pytest.mark.parametrize(
    "job, match",
    [
        (make_job("JOB_STATE_RUNNING"), "status: JOB_STATE_RUNNING"),
        (
            make_job(
                "JOB_STATE_FAILED",
                error={"code": 3, "message": "Failed to import data"},
            ),
            r"JOB_STATE_FAILED \(Failed to import data\)",
        ),
        (make_job("JOB_STATE_SUCCEEDED"), "no output location"),
    ],
)
def test_results_refuse_jobs_without_usable_output(
    job: types.BatchJob, match: str
) -> None:
    provider = GoogleProvider(client=FakeClient(job=job))

    with pytest.raises(RuntimeError, match=match):
        provider.retrieve_results(JOB_NAME)


def test_partially_succeeded_jobs_return_results() -> None:
    client = FakeClient(
        job=make_job("JOB_STATE_PARTIALLY_SUCCEEDED", file_name="files/out"),
        downloads={"files/out": b"{}\n"},
    )

    assert GoogleProvider(client=client).retrieve_results(JOB_NAME) == "{}\n"


def test_download_results_writes_the_output_file(tmp_path: Path) -> None:
    client = FakeClient(downloads={"files/output-123": b'{"key": "r"}\n'})
    destination = tmp_path / "results.jsonl"

    GoogleProvider(client=client).download_results(JOB_NAME, str(destination))

    assert destination.read_bytes() == b'{"key": "r"}\n'


def test_failed_download_keeps_the_existing_file(tmp_path: Path) -> None:
    client = FakeClient(downloads={})
    destination = tmp_path / "results.jsonl"
    destination.write_text("previous")

    with pytest.raises(RuntimeError, match="Empty download"):
        GoogleProvider(client=client).download_results(JOB_NAME, str(destination))
    assert destination.read_text() == "previous"
    assert list(tmp_path.iterdir()) == [destination]


# --- job info ----------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_status, expected",
    [
        ("JOB_STATE_QUEUED", BatchStatus.PENDING),
        ("JOB_STATE_PENDING", BatchStatus.PENDING),
        ("JOB_STATE_UPDATING", BatchStatus.PENDING),
        ("JOB_STATE_PAUSED", BatchStatus.PENDING),
        ("JOB_STATE_RUNNING", BatchStatus.PROCESSING),
        ("JOB_STATE_SUCCEEDED", BatchStatus.COMPLETED),
        ("JOB_STATE_PARTIALLY_SUCCEEDED", BatchStatus.COMPLETED),
        ("JOB_STATE_FAILED", BatchStatus.FAILED),
        ("JOB_STATE_CANCELLING", BatchStatus.CANCELLED),
        ("JOB_STATE_CANCELLED", BatchStatus.CANCELLED),
        ("JOB_STATE_EXPIRED", BatchStatus.EXPIRED),
        ("JOB_STATE_UNSPECIFIED", BatchStatus.PENDING),
    ],
)
def test_from_google_maps_every_status(raw_status: str, expected: BatchStatus) -> None:
    info = BatchJobInfo.from_google(make_job(raw_status).model_dump(mode="json"))

    assert info.status == expected
    assert info.raw_status == raw_status


def test_from_google_normalizes_job_fields() -> None:
    job = make_job(
        gcs_uri="gs://bucket/out/",
        src={"gcs_uri": ["gs://bucket/in.jsonl"]},
        error={"code": 3, "message": "Some requests failed"},
    )

    info = BatchJobInfo.from_google(job.model_dump(mode="json"))

    assert info.id == JOB_NAME
    assert info.provider == "google"
    assert info.timestamps.created_at is not None
    assert info.timestamps.created_at.isoformat() == "2026-12-08T15:23:42+00:00"
    assert info.timestamps.started_at is not None
    assert info.timestamps.completed_at is not None
    assert info.timestamps.failed_at is None
    assert info.request_counts.total == 7
    assert info.request_counts.succeeded == 6
    assert info.request_counts.failed == 1
    assert info.files.input_file_id == "gs://bucket/in.jsonl"
    assert info.files.output_file_id == "gs://bucket/out/"
    assert info.error is not None
    assert info.error.error_message == "Some requests failed"
    assert info.error.error_code == "3"
    assert info.metadata == {"display_name": "Instructor batch job"}
    assert info.model == "publishers/google/models/gemini-3.5-flash-lite"


def test_from_google_handles_missing_fields() -> None:
    info = BatchJobInfo.from_google({"name": "batches/1", "state": "JOB_STATE_FAILED"})

    assert info.status == BatchStatus.FAILED
    assert info.timestamps.created_at is None
    assert info.request_counts.total is None
    assert info.files.input_file_id is None
    assert info.error is None
    assert info.metadata == {}


# --- result parsing ----------------------------------------------------------

PAGE_JSON = '{"tracks": [{"title": "Morning Light", "composer": "Ana Ruiz"}], "ids": {"Morning Light": "T-123"}}'


def vertex_line(key: str | None, response: dict[str, Any], status: str = "") -> str:
    """A Vertex AI output line, trimmed from a real job's output"""
    line: dict[str, Any] = {
        "status": status,
        "processed_time": "2026-12-08T15:27:58.102+00:00",
        "request": {"contents": [{"role": "user", "parts": [{"text": "x"}]}]},
        "response": response,
    }
    if key is not None:
        line["key"] = key
    return json.dumps(line)


def candidate_response(
    parts: list[dict[str, Any]], finish_reason: str = "STOP"
) -> dict[str, Any]:
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": parts},
                "finishReason": finish_reason,
            }
        ],
        "modelVersion": "gemini-3.5-flash-lite",
        "usageMetadata": {"promptTokenCount": 299, "candidatesTokenCount": 58},
    }


def parse(*lines: str) -> list[Any]:
    processor: BatchProcessor[Page] = BatchProcessor(
        "google/gemini-3.5-flash-lite", Page
    )
    return processor.parse_results("\n".join(lines))


def test_parse_results_reads_vertex_success_lines() -> None:
    [result] = parse(vertex_line("page 1/é", candidate_response([{"text": PAGE_JSON}])))

    assert isinstance(result, BatchSuccess)
    assert result.custom_id == "page 1/é"
    assert result.result.ids == {"Morning Light": "T-123"}


def test_parse_results_skips_thought_parts() -> None:
    [result] = parse(
        vertex_line(
            "r",
            candidate_response(
                [
                    {"text": "Let me list the tracks first.", "thought": True},
                    {"text": PAGE_JSON[:40]},
                    {"text": PAGE_JSON[40:]},
                ]
            ),
        )
    )

    assert isinstance(result, BatchSuccess)
    assert result.result.tracks[0].title == "Morning Light"


def test_parse_results_reads_gemini_api_success_lines() -> None:
    line = json.dumps(
        {"key": "r", "response": candidate_response([{"text": PAGE_JSON}])}
    )

    [result] = parse(line)

    assert isinstance(result, BatchSuccess)
    assert result.custom_id == "r"


SCHEMA_ERROR = "Invalid response_json_schema: unrecognized type 'not-a-type'"
SAFETY_BLOCK = {
    "candidates": [
        {"finishReason": "SAFETY", "finishMessage": "Blocked by safety filters"}
    ]
}


@pytest.mark.parametrize(
    "line, error_type, error_message",
    [
        (
            vertex_line("r", candidate_response([{"text": "H"}], "MAX_TOKENS")),
            "incomplete_output",
            None,
        ),
        (
            # Vertex AI: JSON-encoded google.rpc.Status in "status"
            vertex_line("r", {}, json.dumps({"code": 3, "message": SCHEMA_ERROR})),
            "google_error",
            SCHEMA_ERROR,
        ),
        (vertex_line("r", {}, "Internal error"), "google_error", "Internal error"),
        (vertex_line("r", {}, "3"), "google_error", "3"),
        (
            # Gemini API: error object
            json.dumps({"key": "r", "error": {"code": 400, "message": "Bad"}}),
            "google_error",
            "Bad",
        ),
        (
            vertex_line("r", SAFETY_BLOCK),
            "google_safety",
            "Blocked by safety filters",
        ),
        (
            vertex_line("r", {"promptFeedback": {"blockReason": "OTHER"}}),
            "google_other",
            "Prompt blocked: OTHER",
        ),
        (
            vertex_line("r", {"modelVersion": "gemini"}),
            "google_error",
            "Response has no candidates",
        ),
        (
            vertex_line("r", candidate_response([{"text": "not json"}])),
            "extraction_error",
            None,
        ),
        (
            vertex_line("r", candidate_response([{"text": '{"ids": {}}'}])),
            "parsing_error",
            None,
        ),
    ],
)
def test_parse_results_reports_errors(
    line: str, error_type: str, error_message: str | None
) -> None:
    [result] = parse(line)

    assert isinstance(result, BatchError)
    assert result.custom_id == "r"
    assert result.error_type == error_type
    if error_message is not None:
        assert result.error_message == error_message
    assert result.raw_data is not None


def test_parse_results_without_key_uses_unknown() -> None:
    [result] = parse(vertex_line(None, candidate_response([{"text": PAGE_JSON}])))

    assert result.custom_id == "unknown"
