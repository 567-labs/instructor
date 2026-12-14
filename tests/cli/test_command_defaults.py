"""Exercise both Typer entry points and direct Python calls."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
from hypothesis import given, strategies as st
from rich.console import Console
from typer.testing import CliRunner

from instructor.batch import BatchJobInfo, BatchProcessor, providers
from instructor.cli import batch
from instructor.cli.cli import app


@pytest.mark.parametrize("provider", list(batch.PROVIDER_MODEL_MAP))
def test_batch_refresh_uses_the_requested_provider(monkeypatch, provider: str) -> None:
    jobs = Mock(return_value=[])
    monkeypatch.setenv(batch.PROVIDER_API_KEYS[provider], "offline")
    monkeypatch.setattr(batch, "get_jobs", jobs)
    batch.watch(limit=1, provider=provider)
    result = CliRunner().invoke(app, ["batch", "list", "--provider", provider])
    assert result.exit_code == 0, result.output
    assert jobs.call_args_list == [call(1, provider), call(10, provider)]


def test_deprecated_flag_still_selects_anthropic(monkeypatch) -> None:
    jobs = Mock(return_value=[])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline")
    monkeypatch.setattr(batch, "get_jobs", jobs)
    with pytest.warns(DeprecationWarning, match="--use-anthropic"):
        batch.watch(use_anthropic=True)
    jobs.assert_called_once_with(10, "anthropic")


def test_unsupported_batch_delete_does_not_claim_success(monkeypatch) -> None:
    backend = SimpleNamespace(delete_batch=lambda _: {"message": "Unsupported"})
    monkeypatch.setattr(providers, "get_provider", lambda _: backend)
    result = CliRunner().invoke(app, ["batch", "delete", "--batch-id", "local"])
    assert result.exit_code == 0
    assert "Unsupported" in result.output and "successfully" not in result.output


@pytest.mark.parametrize("missing", [False, True])
def test_failed_batch_creation_exits_nonzero_and_preserves_output(tmp_path, missing):
    source, target = tmp_path / "messages", tmp_path / "result"
    if not missing:
        source.write_bytes(b'[]\n\n{"truncated":')
    target.write_bytes(b"previous")
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    args = ["batch", "create", "--messages-file", str(source), "--output-file", str(target)]
    result = CliRunner().invoke(app, [*args, "--response-model", "instructor.batch.models.BatchErrorInfo"])
    assert result.exit_code == 1 and "Error creating batch" in result.output
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


@given(size=st.integers(1, 180), duration=st.integers(0, 600))
def test_full_batch_ids_and_elapsed_time(size, duration):
    """bf113b64, 4a73da05, 78312bb0. Keep full IDs on request and distinguish minutes from hours."""
    ref = "X" * size
    status = dict(id=ref, status="completed", created_at=1, in_progress_at=2, completed_at=2 + 60 * duration)
    job = BatchJobInfo.from_openai(status)
    short = batch.generate_table([job], "openai")
    assert list(short.columns[0]._cells) == [ref if size <= 18 else ref[:15] + "..."]
    assert list(short.columns[4]._cells) == [f"{duration}m" if duration < 60 else f"{duration / 60:.1f}h"]
    full = batch.generate_table([job], "openai", full_id=True)
    assert (list(full.columns[0]._cells), full.columns[0].max_width) == ([ref], None)
    terminal = Console(width=80)
    with terminal.capture() as display:
        terminal.print(full)
    assert display.get().count("X") == size
    assert job.timestamps.completed_at is not None
    job.timestamps.completed_at = job.timestamps.completed_at.replace(tzinfo=None)
    assert batch._duration(job) == "N/A"


def test_live_batch_polling_and_missing_credentials(monkeypatch, capsys):
    api = Mock()
    monkeypatch.setattr(providers, "get_provider", lambda _: api)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    batch.watch()
    api.list_batches.assert_not_called()
    assert "OPENAI_API_KEY" in capsys.readouterr().out

    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    api.list_batches.return_value = [
        BatchJobInfo.from_openai(dict(id="one", status="in_progress", in_progress_at=2)),
        BatchJobInfo.from_openai(dict(id="two", status="pending")),
    ]

    live = MagicMock()
    monkeypatch.setattr("rich.live.Live", live)
    sleep = Mock(side_effect=[None, KeyboardInterrupt])
    monkeypatch.setattr(batch.time, "sleep", sleep)
    with pytest.raises(KeyboardInterrupt):
        batch.watch(limit=7, live=True, poll=13, screen=True)
    assert live.call_args.kwargs["screen"] and sleep.call_args_list == [call(13), call(13)]
    first, last = live.return_value.__enter__.return_value.update.call_args.args[0].columns[4]._cells
    assert str(first).endswith("h") and last == "N/A"
    assert api.list_batches.call_args_list == [call(7), call(7)]
    api.list_batches.side_effect = RuntimeError("list failed")
    assert batch.get_jobs() == [] and "list failed" in capsys.readouterr().out
    with pytest.raises(ValueError, match="Unsupported provider"):
        batch.get_jobs(provider="other")


@pytest.mark.parametrize("action", ["cancel", "delete"])
def test_batch_changes_refresh_only_on_success(action, monkeypatch, capsys):
    backend, refresh = Mock(), Mock()
    change = getattr(backend, action + "_batch")
    change.side_effect = [NotImplementedError("not supported"), ValueError("invalid"), {}]
    monkeypatch.setattr(providers, "get_provider", lambda _: backend)
    monkeypatch.setattr(batch, "watch", refresh)
    for expected in ["not supported", "invalid", "successfully"]:
        getattr(batch, action)("local")
        assert expected in capsys.readouterr().out
    refresh.assert_called_once_with(limit=5, provider="openai")


def test_batch_submit_forwards_the_selected_model_and_options(tmp_path, monkeypatch, capsys):
    source = tmp_path / "input"
    source.write_text("[]\n")
    output = str(tmp_path / "batch")
    batch.create(str(source), "openai/local", "instructor.batch.models.BatchErrorInfo", output)
    assert "instructor batch create-from-file" in capsys.readouterr().out
    submit = Mock(side_effect=["job", RuntimeError("cannot submit")])
    refresh = Mock()
    monkeypatch.setattr(BatchProcessor, "submit_batch", submit)
    monkeypatch.setattr(batch, "watch", refresh)
    batch.create_from_file(output, "openai/local", "test", "12h")
    submit.assert_called_once_with(output, {"description": "test"}, completion_window="12h")
    refresh.assert_called_once_with(limit=5, provider="openai")
    with pytest.warns(DeprecationWarning):
        batch.create_from_file(output, use_anthropic=True)
    assert "cannot submit" in capsys.readouterr().out and refresh.call_count == 1
