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


OPERATIONS = [
    ("submit_batch", "create", "batch", ConnectionError),
    ("get_status", "retrieve", "batch status", ConnectionError),
    ("download_results", "results", "results", OSError),
    ("retrieve_results", "results", "results", OSError),
    ("cancel_batch", "cancel", "batch", PermissionError),
    ("delete_batch", "retrieve", "batch", LookupError),
    ("list_batches", "list", "batches", TimeoutError),
]


def test_abstract_provider_contract():
    assert BatchProvider.__abstractmethods__ == {method for method, *_ in OPERATIONS}
    with pytest.raises(TypeError, match="abstract methods"):
        BatchProvider()  # ty: ignore[call-non-callable]


@pytest.mark.parametrize("name", ["OpenAI", "Anthropic", "Mistral"])
@pytest.mark.parametrize("method,operation,resource,exception", OPERATIONS)
def test_provider_failure(client, tmp_path, caplog, name, method, operation, resource, exception):
    provider, batches, files = client
    if operation == "results":
        endpoint = {"OpenAI": files.content, "Anthropic": batches.results, "Mistral": files.download}[name]
    elif operation == "retrieve" and name == "Mistral":
        endpoint = batches.delete if method == "delete_batch" else batches.get
    else:
        endpoint = getattr(batches, operation)
    action = method.split("_")[0]
    cause = endpoint.side_effect = exception("private service detail")
    kind = RuntimeError if name == "Mistral" or action == "submit" else Exception
    with pytest.raises(kind) as caught:
        if action == "submit":
            provider.submit_batch(io.BytesIO(b"{}"), model="test")
        elif action == "download":
            provider.download_results("job", str(tmp_path / "out"))
        elif action == "list":
            provider.list_batches()
        else:
            getattr(provider, method)("job")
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
    if name == "OpenAI":
        files.with_streaming_response = SimpleNamespace(content=Mock(return_value=closing(response)))
    else:
        files.download.return_value = response
    with pytest.raises(RuntimeError if name == "Mistral" else Exception, match="download interrupted") as caught:
        provider.download_results("job", str(path))
    assert caught.value.__cause__ is failure
    response.close.assert_called_once_with()
    assert path.read_bytes() == b"previous" and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("name", ["OpenAI", "Mistral"])
@pytest.mark.parametrize("memory", [False, True], ids=["file", "rewound-buffer"])
def test_upload_uses_complete_input_before_creating_job(client, tmp_path, name, memory):
    provider, batches, files = client
    payload = b'{"custom_id": "one","body":{"messages":[]}}\n'
    path = tmp_path / "input.jsonl"
    path.write_bytes(payload)
    buffer = io.BytesIO(payload)
    buffer.seek(5 if name == "OpenAI" else len(payload))
    batches.create.return_value.id = "job"

    def upload(*, file, purpose):
        if name == "Mistral":
            filename, stream = file["file_name"], file["content"]
        else:
            filename, stream = file if memory else (None, file)
        assert filename == ("batch.jsonl" if memory or name == "Mistral" else None)
        assert stream.read() == payload and purpose == "batch"
        batches.create.assert_not_called()
        return SimpleNamespace(id="in")

    metadata = {"source": "daily"}
    if name == "Mistral":
        send = files.upload
        defaults = dict(input_files=["in"], metadata={})
        options = dict(model="large", endpoint="/v1/embeddings") if memory else dict(model="small", metadata=metadata)
    else:
        send = files.create
        defaults = dict(input_file_id="in", completion_window="24h", metadata={"description": "Instructor batch job"})
        options = dict(completion_window="48h", metadata=metadata) if memory else {}
    send.side_effect = upload
    assert provider.submit_batch(buffer if memory else str(path), **options) == "job"
    assert not buffer.closed
    send.assert_called_once()
    batches.create.assert_called_once_with(**(dict(endpoint="/v1/chat/completions") | defaults | options))
