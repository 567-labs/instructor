"""SDK failures retain their cause, release the client and never publish a file."""

import io
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from instructor.batch.providers import get_provider

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["OpenAI", "Anthropic", "Mistral"])
@pytest.mark.parametrize(
    "method,operation,resource,exception",
    [
        ("submit_batch", "create", "batch", ConnectionError),
        ("get_status", "retrieve", "batch status", ConnectionError),
        ("download_results", "results", "results", OSError),
        ("retrieve_results", "results", "results", OSError),
        ("cancel_batch", "cancel", "batch", PermissionError),
        ("delete_batch", "retrieve", "batch", LookupError),
        ("list_batches", "list", "batches", TimeoutError),
    ],
)
def test_provider_failure(monkeypatch, tmp_path, caplog, name, method, operation, resource, exception):
    provider = get_provider(name.lower())
    batches, files, close = Mock(), Mock(spec=["create", "upload", "content", "download"]), Mock()
    batches.retrieve.return_value = SimpleNamespace(
        processing_status="ended", status="completed", request_counts=None, output_file_id="out", error_file_id=None
    )
    batches.get.return_value = SimpleNamespace(status="SUCCESS", output_file="out")
    sdk = SimpleNamespace(
        batches=batches,
        messages=SimpleNamespace(batches=batches),
        batch=SimpleNamespace(jobs=batches),
        files=files,
        close=close,
    )
    monkeypatch.setattr(provider, "_client", lambda: sdk)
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
    assert str(caught.value) == f"Failed to {action} {name} {resource}: {cause}"
    assert caught.value.__cause__ is cause
    assert str(cause) not in caplog.text
    close.assert_called_once_with()
    assert not list(tmp_path.iterdir())
