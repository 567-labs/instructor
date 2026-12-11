"""CLI entry points before credentials or optional dependencies are available."""

import importlib.util
import os
import runpy
import sys
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import openai
import pytest
from hypothesis import given, strategies as st
from typer.main import get_group
from typer.testing import CliRunner

from instructor.cli import cli, deprecated_hub, files, main, usage


@pytest.fixture
def anonymous(monkeypatch):
    for key in list(os.environ):
        if key.startswith(("OPENAI_", "ANTHROPIC_", "AZURE_OPENAI_")):
            monkeypatch.delenv(key)
    monkeypatch.setattr(files, "client", None)


COMMANDS = ["", "files", *("files " + name for name in get_group(files.app).commands)]


@pytest.mark.usefixtures("anonymous")
@given(st.sampled_from(COMMANDS))
def test_help_never_constructs_a_client(args):
    """6192284d. Every file command serves help before credentials are available."""
    result = CliRunner().invoke(cli.app, [*args.split(), "--help"])
    assert result.exit_code == 0 and "Usage:" in result.output
    assert files.client is None


@pytest.mark.usefixtures("anonymous")
def test_credentials_are_checked_only_for_an_actual_operation(monkeypatch):
    result = CliRunner().invoke(cli.app, ["files", "delete", "item"])
    assert result.exit_code and isinstance(result.exception, openai.OpenAIError)
    assert files.client is None
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    with files._get_client() as first, openai.OpenAI(api_key="injected") as injected:
        assert isinstance(first, openai.OpenAI) and files._get_client() is first
        files.client = injected
        assert files._get_client() is injected


@pytest.mark.parametrize("module", [None, cli, usage, deprecated_hub])
def test_console_and_module_entry_points_show_help(module, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["instructor", "--help"])
    with pytest.raises(SystemExit) as error:
        if module is None:
            main()
        else:
            runpy.run_path(module.__file__, run_name="__main__")
    assert error.value.code == 0 and "Usage:" in capsys.readouterr().out


def test_missing_extra_and_retired_hub_have_actionable_errors(monkeypatch):
    result = CliRunner().invoke(deprecated_hub.app, [])
    assert result.exit_code == 1 and "https://python.useinstructor.com/examples/" in result.output
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: None)
    with pytest.raises(SystemExit, match=r"instructor\[cli\]"):
        main()


@given(st.text(max_size=35) | st.none())
def test_docs_query_is_encoded_as_one_parameter(query):
    """b5d0fd42. Search terms cannot change the canonical documentation host."""
    with pytest.MonkeyPatch.context() as patch:
        launch = Mock()
        patch.setattr(cli, "launch", launch)
        cli.docs(query)
    url = urlsplit(launch.call_args.args[0])
    assert (url.scheme, url.netloc, url.path, url.fragment) == ("https", "python.useinstructor.com", "/", "")
    assert parse_qs(url.query) == ({"q": [query]} if query else {})


@pytest.mark.usefixtures("anonymous")
def test_retired_commands_cannot_construct_a_client():
    assert "jobs" not in get_group(cli.app).commands
    assert importlib.util.find_spec("instructor.cli.jobs") is None
    result = CliRunner().invoke(cli.app, ["files", "upload", "missing", "--purpose", "fine-tune"])
    assert result.exit_code == 2 and "user_data" in result.output
    assert files.client is None
