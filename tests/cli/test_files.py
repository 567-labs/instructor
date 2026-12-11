"""General file commands through injected SDK clients."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Row
from unittest.mock import Mock

import pytest
import typer
from hypothesis import example, given, settings, strategies as st
from openai import OpenAI
from openai.types import FileObject
from rich.console import Console

from instructor.cli import files
from tests.openai_http import Client, MockTransport, Response


def sdk(handler):
    return OpenAI(
        api_key="offline", base_url="https://test.invalid/v1", http_client=Client(transport=MockTransport(handler))
    )


@pytest.mark.parametrize("streaming", [True, False])
@given(st.binary(max_size=800))
@example(b'{"a": 1}\n\xff\xfe binary')
@settings(max_examples=12)
def test_single_file_download_preserves_raw_bytes(streaming, payload):
    """1e85ddf3. A file download must never round-trip through a text encoding."""
    transport = Mock(return_value=Response(200, content=payload))
    with sdk(transport) as client, TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        patch.setattr(files, "client", client if streaming else Row(files=Row(content=client.files.content)))
        target = Path(root, "out")
        files.download("item", str(target))
        assert target.read_bytes() == payload
    transport.assert_called_once()
    assert transport.call_args.args[0].url.path == "/v1/files/item/content"


@given(st.permutations([1, 2, 3, 4]))
def test_files_table_orders_rows_across_pages(order):
    """1e85ddf3, 4c247185. Follow the last ID even when pages contain overlapping date ranges."""

    def page(request):
        assert "limit" not in request.url.params
        cursor = request.url.params.get("after")
        assert cursor is None or cursor == f"file-{order[1]}"
        nums = order[:2] if cursor is None else order[2:]
        info = dict(filename="file[/].jsonl", object="file", purpose="user_data", status="processed")
        rows = [dict(info, id=f"file-{i}", bytes=i, created_at=i) for i in nums]
        return Response(200, json=dict(object="list", data=rows, has_more=cursor is None))

    with sdk(page) as client, pytest.MonkeyPatch.context() as patch:
        patch.setattr(files, "client", client)
        result = files.get_files()
        assert all(isinstance(row, FileObject) for row in result)
        assert list(files.generate_file_table(result).columns[0]._cells) == [f"file-{i}" for i in (4, 3, 2, 1)]
        patch.setattr(files, "console", Console(width=120))
        with files.console.capture() as output:
            files.list()
        assert output.get().count("[/]") == 4


@pytest.mark.parametrize("command", [files.status, files.upload])
@pytest.mark.parametrize("status", ["error", "processed"])
def test_terminal_file_status_stops_polling(command, status, tmp_path, monkeypatch):
    path = tmp_path / "records"
    path.write_text("{}")
    client = Mock()
    client.files.create.return_value.id = str(path)
    client.files.retrieve.return_value.status = status
    monkeypatch.setattr(files, "client", client)
    monkeypatch.setattr(files.time, "sleep", lambda _: pytest.fail("polled a terminal file"))
    if status == "error":
        with pytest.raises(typer.Exit) as stop:
            command(str(path))
        assert stop.value.exit_code == 1
    else:
        command(str(path))
    client.files.retrieve.assert_called_once_with(str(path))
    if command is files.upload:
        assert client.files.create.call_args.kwargs["purpose"] == "user_data"


@given(st.integers(0, 5), st.sampled_from(["user_data", "vision", "batch", "evals", "assistants"]))
def test_upload_stops_when_processed_or_no_status_is_reported(pending, purpose):
    """1e85ddf3. Keep the file open for upload and stop polling at the first terminal response."""
    client = Mock()
    client.files.create.return_value.id = "file"
    client.files.retrieve.side_effect = [Row(status="uploaded")] * pending + [Row()]
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        patch.setattr(files, "client", client)
        path = Path(root, "records")
        path.write_bytes(b"data")
        files.upload(str(path), purpose=purpose, poll=0)
    opts = client.files.create.call_args.kwargs
    assert opts["file"].closed and opts["purpose"] == purpose
    assert client.files.retrieve.call_count == pending + 1


@pytest.mark.parametrize("fails", [False, True])
def test_delete_signals_failure(fails, monkeypatch):
    client = Mock()
    action = client.files.delete
    monkeypatch.setattr(files, "client", client)
    if fails:
        action.side_effect = RuntimeError("not found")
        with pytest.raises(typer.Exit) as stop:
            files.delete("item")
        assert stop.value.exit_code == 1
    else:
        files.delete("item")
    action.assert_called_once_with("item")
