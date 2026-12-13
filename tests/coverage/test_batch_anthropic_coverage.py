"""Behavior tests for the Anthropic batch provider."""

import io
import json
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import anthropic
import pytest
from anthropic.types import TextBlock
from anthropic.types.messages import MessageBatchIndividualResponse, MessageBatchSucceededResult
from hypothesis import given, strategies as st

from instructor.batch.models import BatchJobInfo, BatchStatus
from instructor.batch.providers.anthropic import AnthropicProvider
from tests.coverage._anthropic import message
from tests.coverage._batch import CREATED_AT, anthropic_batch as make_batch, read

pytestmark = pytest.mark.unit


def make_result(custom_id, text):
    return MessageBatchIndividualResponse(
        custom_id=custom_id,
        result=MessageBatchSucceededResult(type="succeeded", message=message(TextBlock(type="text", text=text))),
    )


def request(custom_id, content):
    return {
        "custom_id": custom_id,
        "params": {"model": "claude-sonnet-4-5", "max_tokens": 128, "messages": [{"role": "user", "content": content}]},
    }


@pytest.fixture(params=[False, True], ids=["stable", "beta"])
def api(monkeypatch, request):
    api = Mock()
    api.retrieve.return_value = make_batch()
    client = SimpleNamespace(messages=SimpleNamespace(batches=api))
    if request.param:
        client = SimpleNamespace(messages=SimpleNamespace(), beta=client)
    monkeypatch.setattr(anthropic, "Anthropic", lambda: client)
    return api


@pytest.mark.parametrize("memory", [False, True], ids=["file", "rewound-buffer"])
def test_upload_ignores_metadata_and_skips_blank_lines(api, tmp_path, capsys, memory):
    api.create.return_value = make_batch("created")
    items = [request("first", "summarize"), request("second", "extract")]
    raw = ("\n   \n".join(map(json.dumps, items)) + "\n").encode()
    buffer = io.BytesIO(raw)
    buffer.seek(4)
    path = tmp_path / "in"
    path.write_bytes(raw)
    job = AnthropicProvider().submit_batch(
        buffer if memory else str(path), metadata={"source": "nightly"}, completion_window="24h"
    )
    assert job == "created" and not buffer.closed
    api.create.assert_called_once_with(requests=items)
    assert "Ignoring: {'source': 'nightly'}" in capsys.readouterr().out


@pytest.mark.parametrize(
    "bad,message", [(b"not-json", "Expecting value"), (None, "Unsupported file_path_or_buffer type")]
)
def test_invalid_submission(api, bad, message):
    with pytest.raises(ValueError, match=message):
        AnthropicProvider().submit_batch(io.BytesIO(bad) if bad else bad)
    api.create.assert_not_called()


def test_status_and_actions(api):
    provider = AnthropicProvider()
    active = make_batch("batch_active", status="in_progress", succeeded=1, processing=2)
    api.retrieve.return_value = api.cancel.return_value = active
    assert provider.get_status(active.id) == dict(
        id=active.id, status="in_progress", created_at=CREATED_AT, request_counts=active.request_counts
    )
    api.retrieve.assert_called_once_with(active.id)
    assert provider.cancel_batch(active.id) == active.model_dump()
    api.cancel.assert_called_once_with(active.id)
    done = api.retrieve.return_value = make_batch("batch_done")
    assert provider.delete_batch(done.id) == dict(
        id=done.id, status="ended", message="Anthropic does not support batch deletion"
    )
    api.retrieve.assert_called_with(done.id)
    api.list.return_value.data = [done, active]
    assert provider.list_batches(limit=2) == [BatchJobInfo.from_anthropic(job.model_dump()) for job in (done, active)]
    api.list.assert_called_once_with(limit=2)


@pytest.mark.parametrize("shape", ["older", "errored", "succeeded"])
def test_results(api, tmp_path, monkeypatch, download, shape):
    monkeypatch.setattr("instructor.batch.providers.anthropic.open", partial(open, encoding="ascii"), raising=False)
    provider = AnthropicProvider()
    items = [make_result("one", "Café ☕ 東京"), make_result("two", "second")]
    if shape == "older":
        api.retrieve.return_value = SimpleNamespace(id="older", processing_status="ended", created_at=CREATED_AT)
        assert provider.get_status("older")["request_counts"] == {}
        api.retrieve.reset_mock()
    elif shape == "errored":
        api.retrieve.return_value = make_batch(errored=2, succeeded=0)
        details = {"type": "invalid_request_error", "message": "Invalid model"}
        result = {"type": "errored", "error": {"type": "error", "error": details}}
        items = [MessageBatchIndividualResponse.model_validate(dict(custom_id="failed", result=result))]
    api.results.return_value = iter(items)
    ref = api.retrieve.return_value.id
    text = read(provider, tmp_path, download, ref)
    assert text == "\n".join(item.model_dump_json() for item in items) + ("\n" if download else "")
    assert ("Café ☕ 東京" in text) == (shape != "errored")
    api.retrieve.assert_called_once_with(ref)
    api.results.assert_called_once_with(ref)


@pytest.mark.parametrize("status", ["failed", "cancelled", "expired", "in_progress"])
def test_refuse_unfinished_results(api, tmp_path, download, status):
    api.retrieve.return_value = SimpleNamespace(processing_status=status)
    message = "Batch not completed, status" if status == "in_progress" else "Batch job failed with status"
    with pytest.raises(Exception, match=f"{message}: {status}"):
        read(AnthropicProvider(), tmp_path, download)
    api.results.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("command", ["provider", "download_file", "results"])
@pytest.mark.parametrize("fails", [False, True])
def test_publish_after_final_result(api, tmp_path, command, fails):
    from instructor.cli import batch as cli

    first, second = make_result("one", "first"), make_result("two", "second")

    def stream():
        yield first
        if fails:
            raise ConnectionError("stream interrupted")
        yield second

    api.results.return_value = stream()
    path = tmp_path / "results.jsonl"
    path.write_bytes(b"previous\n")
    download = {
        "provider": AnthropicProvider().download_results,
        "download_file": partial(cli.download_file, provider="anthropic"),
        "results": partial(cli.results, model="anthropic/claude-sonnet-4-5"),
    }[command]
    with pytest.raises(Exception, match="stream interrupted") if fails and command == "provider" else nullcontext():
        assert download("batch_123", str(path)) is None
    api.results.assert_called_once_with("batch_123")
    assert list(tmp_path.iterdir()) == [path]
    data = f"{first.model_dump_json()}\n{second.model_dump_json()}\n".encode()
    assert path.read_bytes() == (b"previous\n" if fails else data)


@given(st.integers(0, 6), st.booleans())
def test_result_stream_keeps_its_sdk_client_alive(n, fails):
    """ff198b6c. Close the client once, after the last read, even on failure."""
    import weakref

    def results(owner, ref):
        assert ref == "batch_123"
        for i in range(n):
            assert owner() is not None
            OwnedClient.close.assert_not_called()
            yield make_result(str(i), "streamed")
        assert owner() is not None
        OwnedClient.close.assert_not_called()
        if fails:
            raise ConnectionError("interrupted")

    class OwnedClient:
        close = Mock()

        def __init__(self):
            api = SimpleNamespace(retrieve=make_batch, results=partial(results, weakref.ref(self)))
            self.messages = SimpleNamespace(batches=api)

    outcome = pytest.raises(Exception, match="interrupted") if fails else nullcontext()
    with patch.object(anthropic, "Anthropic", OwnedClient), outcome:
        rows = AnthropicProvider().retrieve_results("batch_123").splitlines()
        assert [int(json.loads(row)["custom_id"]) for row in rows] == list(range(n))
    OwnedClient.close.assert_called_once_with()


@given(st.integers(0, 1000), st.sampled_from(["in_progress", "canceling", "ended"]))
def test_anthropic_jobs_accept_native_sdk_statuses(n, status):
    """2482a16a. Preserve the exact cancellation state and every request count."""
    states = {"in_progress": BatchStatus.PROCESSING, "canceling": BatchStatus.CANCELLED, "ended": BatchStatus.COMPLETED}
    canceled = n if status == "ended" else 0
    batch = make_batch(status=status, processing=n - canceled, canceled=canceled)
    job = BatchJobInfo.from_anthropic(batch.model_dump())
    assert job.status is states[status]
    assert job.raw_status == status
    assert job.timestamps.cancelled_at == batch.cancel_initiated_at
    assert job.timestamps.completed_at == batch.ended_at
    assert job.request_counts.total == n + 2
    assert job.raw_data == batch.model_dump()
