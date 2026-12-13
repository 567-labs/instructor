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

ADMIN = {"OPENAI_ADMIN_KEY": "secret"}


class Page(BytesIO):
    def __init__(self, *, data=(), more=False, cursor=None, status=200):
        super().__init__(json.dumps({"data": data, "has_more": more, "next_page": cursor}).encode())
        self.status = status


@pytest.mark.parametrize(
    "admin,args,missing",
    [({}, [], "OPENAI_ADMIN_KEY"), (ADMIN, [], "--project-id"), (ADMIN, ["--project-id", " "], "--project-id")],
)
def test_project_credentials_never_escalate_or_leak(admin, args, missing):
    env = {"OPENAI_API_KEY": "project-key", **admin}
    with patch.dict("os.environ", env, clear=True), patch.object(usage, "HTTPSConnection") as connect:
        result = CliRunner().invoke(cli.app, ["usage", "list", *args])
        assert result.exit_code == 2
        output = unstyle(result.output)
        assert missing in output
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
        path, group = ("costs", "line_item") if costs else ("usage/completions", "model")
        projects = [project] if project else None
        for request, page in zip(client.request.call_args_list, [None, [cursor]], strict=True):
            method, url = request.args
            parts = urlsplit(url)
            assert (method, parts.scheme, parts.netloc, parts.fragment) == ("GET", "", "", "")
            assert parts.path == "/v1/organization/" + path
            query = parse_qs(parts.query)
            assert (query["group_by[]"], query.get("project_ids[]"), query.get("page")) == ([group], projects, page)
            assert int(query["start_time"][0]) // 86400 + max(1, days) - 1 == (int(query["end_time"][0]) - 1) // 86400
            assert request.kwargs == {"headers": {"Authorization": "Bearer key"}}


@pytest.mark.parametrize(
    "status,expected,count", [(200, ValueError, 2), (302, RuntimeError, 1), (401, RuntimeError, 1)]
)
def test_failures_stop_without_redirects_or_loops(status, expected, count):
    with patch.object(usage, "HTTPSConnection") as connect:
        client = connect.return_value
        client.getresponse.side_effect = lambda: Page(status=status, more=True, cursor="repeat")
        with pytest.raises(expected, match="repeated cursor|HTTP"):
            list(usage._buckets("key", 1, None, False))
        assert client.request.call_count == count
        client.close.assert_called_once()


ITEM = {"line_item": "storage", "amount": {"currency": "usd", "value": 0.000123}}
COUNTS = {"num_model_requests": 1, "input_tokens": 909, "output_tokens": 27, "model": "new-model"}


@pytest.mark.parametrize(
    "row,args,expected",
    [
        (ITEM, ["--costs", "--project-id", "project"], ("Project costs", "usd", "0.000123")),
        (COUNTS, [], ("Organization usage", "new-model", "909")),
    ],
    ids=["costs", "usage"],
)
def test_cli_shows_reported_values(row, args, expected):
    with patch.dict("os.environ", ADMIN, clear=True), patch.object(usage, "HTTPSConnection") as connect:
        connect.return_value.getresponse.return_value = Page(data=[{"start_time": 0, "results": [row]}])
        result = CliRunner().invoke(cli.app, ["usage", "list", "--n", "7", *args])
    assert result.exit_code == 0
    assert all(value in result.output for value in ("1970-01-01", *expected))
