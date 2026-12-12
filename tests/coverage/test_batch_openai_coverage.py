"""Behavior tests for the OpenAI batch provider and the provider contract."""

from __future__ import annotations

import io
from functools import partial
from itertools import chain, repeat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import openai
import pytest
from hypothesis import given, strategies as st

from instructor.batch.models import BatchJobInfo
from instructor.batch.providers.openai import OpenAIProvider, _copy_file, _result_ids
from tests.coverage._batch import read
from tests.coverage._openai import batch

pytestmark = pytest.mark.unit


@pytest.fixture
def sdk(monkeypatch):
    client = SimpleNamespace(files=Mock(spec=["create", "content"]), batches=Mock(), waits=[])
    client.files.content.return_value = SimpleNamespace(text='{"ok": true}\n')
    client.batches.retrieve.return_value = batch()
    monkeypatch.setattr(openai, "OpenAI", lambda: client)
    monkeypatch.setattr("instructor.batch.providers.openai.time.sleep", client.waits.append)
    return client


@pytest.mark.parametrize("error", [ValueError("bad input"), TypeError("bad file")])
def test_upload_validation_is_not_wrapped(sdk, error):
    sdk.files.create.side_effect = error
    with pytest.raises(type(error)) as caught:
        OpenAIProvider().submit_batch(io.BytesIO(b"{}"))
    assert caught.value is error
    sdk.batches.create.assert_not_called()


def test_status_with_missing_counts(sdk):
    sdk.batches.retrieve.return_value = batch(status="in_progress").model_copy(
        update={"request_counts": SimpleNamespace(total=4)}
    )
    assert OpenAIProvider().get_status("batch_123") == dict(
        id="batch_123",
        status="in_progress",
        created_at=1_700_000_000,
        request_counts=dict(total=4, completed=0, failed=0),
    )
    sdk.batches.retrieve.assert_called_once_with("batch_123")


file_id = st.sampled_from([None, "", "out", "err"])


@given(file_id, file_id, st.booleans(), st.booleans(), st.sampled_from(["completed", "expired", "cancelled"]))
def test_never_download_missing_or_duplicate_result_files(output, error, completed, failed, status):
    """60437eff. A finished request needs its file before either result is downloaded."""

    job = batch(status=status, output_file_id=output, error_file_id=error, counts=(2, int(completed), int(failed)))
    files = _result_ids(job)
    missing = any(needed and not ref for ref, needed in ((output, completed), (error, failed)))
    if missing or status == "completed" and not (output or error):
        assert files is None
    else:
        assert files is not None and all(files) and len(files) == len(set(files))
        assert set(files) == {ref for ref in (output, error) if ref}
        if output:
            assert files[0] == output


@pytest.mark.parametrize("status", ["cancelled", "expired", "completed"])
@pytest.mark.parametrize("delayed", [False, True])
def test_joined_outputs_and_polling(sdk, tmp_path, capsys, status, delayed, download):
    job = batch(status=status, error_file_id="err", counts=(2, 1, 1))
    sdk.batches.retrieve.side_effect = [job.model_copy(update={"output_file_id": None}), job] if delayed else [job]
    assert read(OpenAIProvider(), tmp_path, download) == '{"ok": true}\n{"ok": true}'
    assert sdk.files.content.call_args_list == [call("out"), call("err")]
    assert sdk.batches.retrieve.call_args_list == [call(job.id)] * (1 + delayed)
    assert sdk.waits == ([5] if delayed else [])
    output = capsys.readouterr().out
    assert ("waiting 5s (attempt 1/10)" in output) == delayed
    assert ("Result files now available" in output) == delayed


@pytest.mark.parametrize("failed", [False, True])
def test_single_output_keeps_utf8_and_final_newline(sdk, monkeypatch, tmp_path, download, failed):
    monkeypatch.setattr("instructor.batch.providers.openai.open", partial(open, encoding="ascii"), raising=False)
    job = batch(output_file_id=None, error_file_id="err", counts=(3, 0, 3)) if failed else batch(counts=(1, 1, 0))
    sdk.batches.retrieve.return_value = job
    text = sdk.files.content.return_value.text = '{"content": "Café ☕ 東京"}\n'
    assert read(OpenAIProvider(), tmp_path, download) == text
    sdk.batches.retrieve.assert_called_once_with(job.id)
    sdk.files.content.assert_called_once_with("err" if failed else "out")


@pytest.mark.parametrize("status", ["cancelled", "expired"])
def test_no_completed_requests_needs_no_files(sdk, tmp_path, download, status):
    sdk.batches.retrieve.return_value = batch(status=status, output_file_id=None, counts=(5, 0, 0))
    assert read(OpenAIProvider(), tmp_path, download) == ""
    sdk.files.content.assert_not_called()
    assert not sdk.waits


@pytest.mark.parametrize(
    "statuses,waits,message",
    [
        (["in_progress"], 0, "Batch not completed, status: in_progress"),
        (["completed", "failed"], 1, "Batch status changed to failed"),
        (["completed"], 10, "No result files available after 10 retries"),
    ],
)
def test_stop_waiting_without_publishing(sdk, tmp_path, statuses, waits, message, download):
    jobs = [batch(status=s, output_file_id=None) for s in statuses]
    sdk.batches.retrieve.side_effect = chain(jobs, repeat(jobs[-1]))
    with pytest.raises(Exception, match=message):
        read(OpenAIProvider(), tmp_path, download)
    assert sdk.waits == list(range(5, 5 + waits))
    assert sdk.batches.retrieve.call_args_list == [call("batch_123")] * (1 + waits)
    sdk.files.content.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_job_actions(sdk):
    provider = OpenAIProvider()
    cancelled = batch(id="batch_cancel", status="cancelled")
    sdk.batches.cancel.return_value = cancelled
    assert provider.cancel_batch(cancelled.id) == cancelled.model_dump()
    sdk.batches.cancel.assert_called_once_with(cancelled.id)
    assert provider.delete_batch("batch_123") == dict(
        id="batch_123", status="completed", message="OpenAI does not support batch deletion"
    )
    done = batch(counts=(4, 4, 0))
    sdk.batches.list.return_value.data = [done]
    assert provider.list_batches(limit=3) == [BatchJobInfo.from_openai(done.model_dump())]
    sdk.batches.list.assert_called_once_with(limit=3)


@pytest.mark.parametrize("write_fails", [False, True])
def test_download_results_replaces_existing_file_only_after_full_write(sdk, tmp_path: Path, write_fails: bool) -> None:
    # A lone surrogate cannot be encoded, so the write fails mid-download.
    sdk.files.content.return_value.text = "new\ud800" if write_fails else "new\n"
    provider = OpenAIProvider()
    destination = tmp_path / "results.jsonl"
    destination.write_text("previous\n")

    if write_fails:
        with pytest.raises(Exception, match="encode"):
            provider.download_results("batch_1", str(destination))
    else:
        provider.download_results("batch_1", str(destination))

    assert destination.read_text() == ("previous\n" if write_fails else "new\n")
    assert list(tmp_path.iterdir()) == [destination]


@given(st.lists(st.binary(max_size=32), max_size=12), st.booleans(), st.integers(0, 20))
def test_streamed_file_join_preserves_bytes(chunks, trim: bool, tail: int):
    """786cd9ce, f4d74247. Trim only trailing newlines when joining files."""

    output = io.BytesIO()
    output.write(b"previous file\n")
    chunks += [b"\xe6", b"\x9d", b"\xb1"] + [b"\n"] * tail
    data = b"".join(chunks)
    _copy_file(chunks, output, trim=trim)
    assert output.getvalue() == b"previous file\n" + (data.rstrip(b"\n") if trim else data)
