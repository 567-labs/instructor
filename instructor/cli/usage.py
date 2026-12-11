"""Report organization token use or estimate costs for historical project records."""

from __future__ import annotations

import asyncio
import builtins
import os
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from typing import Any, get_args

import typer
from rich.console import Console
from rich.table import Table

from instructor._types import _alias as snapshots
from instructor._types._alias import ModelNames

app = typer.Typer()
console = Console()
api_key = os.environ.get("OPENAI_API_KEY")
_Row = dict[str, Any]
_Price = dict[str, float] | float


async def _days(dates: Iterable[str]) -> builtins.list[_Row]:
    import aiohttp

    headers = {"Authorization": f"Bearer {api_key}"}
    async with aiohttp.ClientSession(headers=headers, raise_for_status=True) as session:

        async def fetch(date: str) -> _Row:
            async with session.get("https://api.openai.com/v1/usage", params={"date": date}) as response:
                return await response.json()

        return await asyncio.gather(*(fetch(date) for date in dates))


async def fetch_usage(date: str) -> _Row:
    return (await _days([date]))[0]


async def get_usage_for_past_n_days(n_days: int) -> builtins.list[_Row]:
    today = datetime.now().date()
    dates = ((today - timedelta(days=i)).isoformat() for i in range(max(1, n_days)))
    with console.status("Fetching usage data..."):
        days = await _days(dates)
    return [row for day in days for row in day.get("data", [])]


# Historical prices per token, retained for compatibility with old reports.
MODEL_COSTS: dict[str, _Price] = {
    name: {"prompt": prompt / 1000, "completion": completion / 1000}
    for family, prompt, completion in (
        (snapshots.Omni, 0.005, 0.015),
        (snapshots.Turbo, 0.01, 0.03),
        (snapshots.GPT4, 0.03, 0.06),
        (snapshots.Long4, 0.06, 0.12),
        (snapshots.GPT35, 0.0005, 0.0015),
        (snapshots.Long35, 0.003, 0.004),
        (snapshots.Early35, 0.0015, 0.002),
        (snapshots.Preview35, 0.001, 0.002),
    )
    for name in get_args(family)
} | {
    name: cost / 1000
    for family, cost in ((snapshots.Small, 0.00002), (snapshots.Large, 0.00013), (snapshots.Ada, 0.0001))
    for name in get_args(family)
}


def get_model_cost(model: ModelNames | str) -> _Price:
    if model in MODEL_COSTS:
        return MODEL_COSTS[model]
    for prefix in ("gpt-3.5-turbo-16k", "gpt-3.5-turbo", "gpt-4-turbo", "gpt-4-32k", "gpt-4o", "gpt-4"):
        if model.startswith(prefix):
            return MODEL_COSTS["gpt-4-turbo-preview" if prefix == "gpt-4-turbo" else prefix]
    raise ValueError(f"Cost for model {model} not found")


def calculate_cost(snapshot_id: ModelNames | str, n_context_tokens: int, n_generated_tokens: int) -> float:
    rate = get_model_cost(snapshot_id)
    if isinstance(rate, dict):
        return rate["prompt"] * n_context_tokens + rate["completion"] * n_generated_tokens
    return rate * (n_context_tokens + n_generated_tokens)


def group_and_sum_by_date_and_snapshot(usage_data: builtins.list[_Row]) -> Table:
    summary: dict[tuple[str, str], tuple[int, float]] = {}
    for row in usage_data:
        day = datetime.fromtimestamp(row["aggregation_timestamp"]).date().isoformat()
        key = day, row["snapshot_id"]
        requests, total = summary.get(key, (0, 0.0))
        cost = calculate_cost(row["snapshot_id"], row["n_context_tokens_total"], row["n_generated_tokens_total"])
        summary[key] = requests + row["n_requests"], total + cost

    table = Table(title="Usage Summary by Date, Snapshot, and Cost")
    table.add_column("Date", style="dim")
    table.add_column("Model", style="dim")
    table.add_column("Total Requests", justify="right")
    table.add_column("Total Cost ($)", justify="right")
    for (date, model), (requests, amount) in sorted(summary.items(), reverse=True):
        table.add_row(date, model, str(requests), f"{amount:.2f}")
    return table


async def _organization_table(days: int, key: str) -> Table:
    import aiohttp

    # Daily buckets use UTC. Page cursors are data, never destinations for credentials.
    end = int(datetime.now(timezone.utc).timestamp())
    start = (end // 86400 - max(1, days) + 1) * 86400
    url = "https://api.openai.com/v1/organization/usage/completions"
    params = {
        "start_time": str(start),
        "end_time": str(end + 1),
        "group_by[]": "model",
        "bucket_width": "1d",
        "limit": "31",
    }
    table = Table("Date (UTC)", "Model", "Requests", "Input tokens", "Output tokens", title="Organization usage")
    seen = set()
    async with aiohttp.ClientSession(headers={"Authorization": f"Bearer {key}"}, raise_for_status=True) as session:
        while True:
            async with session.get(url, params=params, allow_redirects=False) as response:
                page = await response.json()
            for bucket in page["data"]:
                day = datetime.fromtimestamp(bucket["start_time"], timezone.utc).date().isoformat()
                for row in bucket["results"]:
                    counts = (str(row[k]) for k in ("num_model_requests", "input_tokens", "output_tokens"))
                    table.add_row(day, row.get("model") or "unknown", *counts)
            if not page["has_more"]:
                return table
            cursor = page.get("next_page")
            if not cursor or cursor in seen:
                raise ValueError("OpenAI usage pagination returned a missing or repeated cursor")
            seen.add(cursor)
            params["page"] = cursor


@app.command(help="Displays OpenAI API usage data for the past N days.")
def list(n: int = 0) -> None:
    if not api_key and (admin := os.environ.get("OPENAI_ADMIN_KEY")):
        console.print(asyncio.run(_organization_table(n, admin)))
    else:
        console.print(group_and_sum_by_date_and_snapshot(asyncio.run(get_usage_for_past_n_days(n))))


if __name__ == "__main__":
    app()
