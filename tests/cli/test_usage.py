"""Report only explicitly authorized usage, with no price estimates or redirects."""

import json
from io import BytesIO
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pytest
from click import unstyle
from hypothesis import example, given, strategies as st
from typer.testing import CliRunner

from instructor.cli import cli, usage


class Page(BytesIO):
    def __init__(self, *, data=(), more=False, cursor=None, status=200):
        super().__init__(json.dumps({"data": data, "has_more": more, "next_page": cursor}).encode())
        self.status = status


@pytest.mark.parametrize("admin,project", [(None, None), ("secret", None), ("secret", " ")])
def test_project_credentials_never_escalate_or_leak(monkeypatch, admin, project):
    monkeypatch.setenv("OPENAI_API_KEY", "project-key")
    monkeypatch.delenv("OPENAI_ADMIN_KEY", raising=False)
    if admin:
        monkeypatch.setenv("OPENAI_ADMIN_KEY", admin)
    with patch.object(usage, "HTTPSConnection") as connect:
        args = ["--project-id", project] if project is not None else []
        result = CliRunner().invoke(cli.app, ["usage", "list", *args])
        assert result.exit_code == 2
        output = unstyle(result.output)
        assert ("--project-id" if admin else "OPENAI_ADMIN_KEY") in output
        assert "project-key" not in output and "secret" not in output
        connect.assert_not_called()


@example(days=33, cursor="https://elsewhere.invalid/next?x=1", project="project/42", costs=False)
@given(
    days=st.integers(0, 100), cursor=st.text(min_size=1), project=st.none() | st.text(min_size=1), costs=st.booleans()
)
def test_pagination_cannot_change_origin_scope_or_day_range(days, cursor, project, costs):
    with patch.object(usage, "HTTPSConnection") as connect:
        client = connect.return_value
        client.getresponse.side_effect = [Page(data=[1], more=True, cursor=cursor), Page(data=[2])]
        assert list(usage._buckets("key", days, project, costs)) == [1, 2]
        connect.assert_called_once_with("api.openai.com", timeout=30)
        client.close.assert_called_once()
        for request, page in zip(client.request.call_args_list, [None, [cursor]], strict=True):
            method, url = request.args
            parts = urlsplit(url)
            assert method == "GET" and not parts.netloc and not parts.fragment
            assert parts.path == "/v1/organization/" + ("costs" if costs else "usage/completions")
            query = parse_qs(parts.query)
            assert query["group_by[]"] == (["line_item"] if costs else ["model"])
            assert query.get("page") == page and query.get("project_ids[]") == ([project] if project else None)
            assert int(query["start_time"][0]) // 86400 + max(1, days) - 1 == (int(query["end_time"][0]) - 1) // 86400
            assert request.kwargs == {"headers": {"Authorization": "Bearer key"}}


@pytest.mark.parametrize("status", [200, 302, 401])
def test_failures_stop_without_redirects_or_loops(status):
    with patch.object(usage, "HTTPSConnection") as connect:
        client = connect.return_value
        client.getresponse.side_effect = lambda: Page(status=status, more=True, cursor="repeat")
        with pytest.raises((ValueError, RuntimeError), match="repeated cursor|HTTP"):
            list(usage._buckets("key", 1, None, False))
        assert client.request.call_count == (2 if status == 200 else 1)
        client.close.assert_called_once()


@pytest.mark.parametrize("costs", [True, False])
def test_cli_shows_reported_values(monkeypatch, costs):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_ADMIN_KEY", "local-admin")
    item = {"line_item": "storage", "amount": {"currency": "usd", "value": 0.000123}}
    counts = {"num_model_requests": 1, "input_tokens": 909, "output_tokens": 27, "model": "new-model"}
    with patch.object(usage, "HTTPSConnection") as connect:
        bucket = {"start_time": 0, "results": [item if costs else counts]}
        connect.return_value.getresponse.return_value = Page(data=[bucket])
        args = ["--costs", "--project-id", "project"] if costs else []
        result = CliRunner().invoke(cli.app, ["usage", "list", "--n", "7", *args])
    assert result.exit_code == 0
    expected = ("Project costs", "usd", "0.000123") if costs else ("Organization usage", "new-model", "909")
    assert all(value in result.output for value in ("1970-01-01", *expected))
