"""Batch transfers preserve caller-owned files and release the SDK client."""

import io
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from instructor.batch.providers import BatchProvider, get_provider

pytestmark = pytest.mark.unit


@pytest.fixture
def client(monkeypatch, name):
    provider = get_provider(name.lower())
    sdk = Mock(files=Mock(spec=["create", "upload", "content", "download"]))
    batches = {"OpenAI": sdk.batches, "Anthropic": sdk.messages.batches, "Mistral": sdk.batch.jobs}[name]
    batches.retrieve.return_value = SimpleNamespace(
        processing_status="ended", status="completed", request_counts=None, output_file_id="out", error_file_id=None
    )
    batches.get.return_value = SimpleNamespace(status="SUCCESS", output_file="out")
    monkeypatch.setattr(provider, "_client", lambda: sdk)
    yield provider, batches, sdk.files
    sdk.close.assert_called_once_with()


SDK_ERRORS = {"OpenAI": Exception, "Anthropic": Exception, "Mistral": RuntimeError}
OPERATIONS = [
    ("submit_batch", "create", "batch", ConnectionError),
    ("get_status", "retrieve", "batch status", ConnectionError),
    ("download_results", "results", "results", OSError),
    ("retrieve_results", "results", "results", OSError),
    ("cancel_batch", "cancel", "batch", PermissionError),
    ("delete_batch", "delete", "batch", LookupError),
    ("list_batches", "list", "batches", TimeoutError),
]


def test_abstract_provider_contract():
    assert BatchProvider.__abstractmethods__ == {method for method, *_ in OPERATIONS}
    with pytest.raises(TypeError, match="abstract methods"):
        BatchProvider()  # ty: ignore[call-non-callable]


@pytest.mark.parametrize("name", SDK_ERRORS)
@pytest.mark.parametrize("method,operation,resource,exception", OPERATIONS)
def test_provider_failure(client, tmp_path, caplog, name, method, operation, resource, exception):
    provider, batches, files = client
    overrides = {
        "OpenAI": {"delete": batches.retrieve, "results": files.content},
        "Anthropic": {"delete": batches.retrieve},
        "Mistral": {"retrieve": batches.get, "results": files.download},
    }[name]
    endpoint = overrides.get(operation, getattr(batches, operation))
    action = method.split("_")[0]
    cause = endpoint.side_effect = exception("private service detail")
    kind = RuntimeError if action == "submit" else SDK_ERRORS[name]
    arguments = {
        "submit": {"file_path_or_buffer": io.BytesIO(b"{}"), "model": "test"},
        "download": {"batch_id": "job", "file_path": str(tmp_path / "out")},
        "list": {},
    }
    with pytest.raises(kind) as caught:
        getattr(provider, method)(**arguments.get(action, {"batch_id": "job"}))
    assert type(caught.value) is kind
    assert str(caught.value) == f"Failed to {action} {name} {resource}: {cause}"
    assert caught.value.__cause__ is cause
    assert str(cause) not in caplog.text
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name,stream", [("OpenAI", True), ("Mistral", True), ("Mistral", False)])
def test_interrupted_download_keeps_previous_file(client, name, stream, tmp_path):
    """7962b7ae, ff198b6c. Close the failed transfer without publishing partial data."""
    provider, _, files = client
    path = tmp_path / "results.jsonl"
    path.write_bytes(b"previous")
    failure = OSError("download interrupted")

    def chunks(*, chunk_size):
        assert chunk_size == 65536
        yield b"partial"
        raise failure

    response = Mock(spec=["close", "read"])
    response.read.side_effect = failure
    if stream:
        response.iter_bytes = chunks
    files.with_streaming_response = SimpleNamespace(content=Mock(return_value=closing(response)))
    files.download.return_value = response
    with pytest.raises(SDK_ERRORS[name], match="download interrupted") as caught:
        provider.download_results("job", str(path))
    assert caught.value.__cause__ is failure
    response.close.assert_called_once_with()
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == {path: b"previous"}


@pytest.mark.parametrize(
    "name,memory,options",
    [
        ("OpenAI", False, {}),
        ("OpenAI", True, {"completion_window": "48h", "metadata": {"source": "daily"}}),
        ("Mistral", False, {"model": "small", "metadata": {"source": "daily"}}),
        ("Mistral", True, {"model": "large", "endpoint": "/v1/embeddings"}),
    ],
    ids=["file-OpenAI", "rewound-buffer-OpenAI", "file-Mistral", "rewound-buffer-Mistral"],
)
def test_upload_uses_complete_input_before_creating_job(client, tmp_path, name, memory, options):
    provider, batches, files = client
    payload = b'{"custom_id": "one","body":{"messages":[]}}\n'
    path = tmp_path / "input.jsonl"
    path.write_bytes(payload)
    buffer = io.BytesIO(payload)
    openai = dict(input_file_id="in", completion_window="24h", metadata={"description": "Instructor batch job"})
    send, offset, defaults = {
        "OpenAI": (files.create, 5, openai),
        "Mistral": (files.upload, len(payload), dict(input_files=["in"], metadata={})),
    }[name]
    buffer.seek(offset)
    batches.create.return_value.id = "job"

    def upload(*, file, purpose):
        if name == "Mistral":
            assert file["file_name"] == "batch.jsonl"
            file = file["content"]
        elif memory:
            filename, file = file
            assert filename == "batch.jsonl"
        assert (file.read(), purpose) == (payload, "batch")
        batches.create.assert_not_called()
        return SimpleNamespace(id="in")

    send.side_effect = upload
    assert provider.submit_batch(buffer if memory else str(path), **options) == "job"
    assert not buffer.closed
    send.assert_called_once()
    batches.create.assert_called_once_with(**(dict(endpoint="/v1/chat/completions") | defaults | options))
