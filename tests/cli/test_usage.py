"""Historical usage prices and concurrent reads through one session."""

from contextlib import asynccontextmanager
from datetime import date, timedelta
from types import SimpleNamespace
from typing import get_args
from unittest.mock import AsyncMock

import aiohttp
import pytest
from hypothesis import given, strategies as st

from instructor.cli import usage


@given(n=st.integers(0, 10**6), m=st.integers(0, 10**6))
def test_price_table_and_daily_aggregation(n, m):
    """c1aa5a16, b4531ba5, 70334887, 041f83bc, d2648f54. Preserve historical snapshot rates."""
    assert set(get_args(usage.ModelNames)) - {"gpt-6-luna"} == usage.MODEL_COSTS.keys()
    for snapshot in ("text-embedding-ada-002", "text-embedding-ada-002-v2"):
        assert usage.calculate_cost(snapshot, n, m) == pytest.approx((n + m) / 10_000_000)
    chat = "gpt-4-turbo-preview"
    embedding = "text-embedding-3-small"
    for alias in ("gpt-4-turbo", "gpt-4-turbo-2024-04-09", "gpt-4-turbo-new"):
        assert usage.calculate_cost(alias, n, m) == usage.calculate_cost(chat, n, m)
    assert usage.calculate_cost("gpt-4o-2024-05-13", n, m) == usage.calculate_cost("gpt-4o", n, m)
    # The historic table has no separate mini price.
    assert usage.get_model_cost("gpt-4o-mini") is usage.get_model_cost("gpt-4o")
    price = usage.calculate_cost(chat, n, m)
    assert price == pytest.approx((n + 3 * m) / 100_000)
    assert usage.calculate_cost(embedding, n, m) == pytest.approx((n + m) / 50_000_000)
    row = dict(aggregation_timestamp=1700000000, n_context_tokens_total=n, n_generated_tokens_total=m, n_requests=7)
    rows = [dict(row, snapshot_id=model) for model in [chat, embedding, chat]]
    table = usage.group_and_sum_by_date_and_snapshot(rows)
    assert list(table.columns[1]._cells) == [embedding, chat]
    assert list(table.columns[2]._cells) == ["7", "14"]
    assert list(table.columns[3]._cells)[1] == f"{2 * price:.2f}"
    with pytest.raises(ValueError, match="not found"):
        usage.get_model_cost("unknown")


@pytest.mark.parametrize("days", [0, 1, 5])
async def test_days_share_one_session_and_preserve_order(days, monkeypatch):
    closed = []

    @asynccontextmanager
    async def fetch(url, params):
        assert url == "https://api.openai.com/v1/usage"
        yield SimpleNamespace(json=AsyncMock(return_value={"data": [params]}))

    @asynccontextmanager
    async def session(headers, raise_for_status):
        assert raise_for_status and headers == {"Authorization": "Bearer local"}
        yield SimpleNamespace(get=fetch)
        closed.append(True)

    monkeypatch.setattr(usage, "api_key", "local")
    monkeypatch.setattr(aiohttp, "ClientSession", session)
    today = date.today()
    rows = await usage.get_usage_for_past_n_days(days)
    assert rows == [dict(date=str(today - timedelta(days=i))) for i in range(max(1, days))]
    assert await usage.fetch_usage(str(today)) == {"data": rows[:1]}
    assert len(closed) == 2


def test_empty_usage_still_prints_a_summary(monkeypatch, capsys):
    day = AsyncMock(return_value=[])
    monkeypatch.setattr(usage, "get_usage_for_past_n_days", day)
    usage.list(2)
    day.assert_awaited_once_with(2)
    assert "Usage Summary" in capsys.readouterr().out


@pytest.mark.parametrize("repeat", [False, True])
def test_organization_pagination_keeps_admin_key_on_openai(repeat, monkeypatch, capsys):
    cursor = "https://local.invalid/next"
    calls = []

    @asynccontextmanager
    async def get(url, params, allow_redirects):
        assert not allow_redirects and url == "https://api.openai.com/v1/organization/usage/completions"
        assert params["group_by[]"] == "model" and params["limit"] == "31"
        assert int(params["start_time"]) // 86400 + 32 == (int(params["end_time"]) - 1) // 86400
        calls.append(params.get("page"))
        counts = dict(model="new", num_model_requests=14, input_tokens=909, output_tokens=42)
        bucket = dict(start_time=int(params["start_time"]), results=[counts])
        page = dict(data=[bucket], has_more=len(calls) == 1 or repeat, next_page=cursor)
        yield SimpleNamespace(json=AsyncMock(return_value=page))

    @asynccontextmanager
    async def session(headers, raise_for_status):
        assert headers == {"Authorization": "Bearer local-admin"} and raise_for_status
        yield SimpleNamespace(get=get)

    monkeypatch.setattr(usage, "api_key", None)
    monkeypatch.setenv("OPENAI_ADMIN_KEY", "local-admin")
    monkeypatch.setattr(aiohttp, "ClientSession", session)
    if repeat:
        with pytest.raises(ValueError, match="repeated cursor"):
            usage.list(33)
    else:
        usage.list(33)
        output = capsys.readouterr().out
        assert "Organization usage" in output and "909" in output and "Cost" not in output
    assert calls == [None, cursor]
