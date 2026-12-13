"""Read daily usage and billed costs from OpenAI's organization reporting API."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal
from http.client import HTTPSConnection
from typing import Annotated, Any
from urllib.parse import urlencode

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer()
console = Console()


def _buckets(key: str, days: int, project: str | None, costs: bool) -> Iterator[dict[str, Any]]:
    end = int(datetime.now(timezone.utc).timestamp())
    start = (end // 86400 - max(1, days) + 1) * 86400
    resource = "costs" if costs else "usage/completions"
    params = {
        "start_time": str(start),
        "end_time": str(end + 1),
        "group_by[]": "line_item" if costs else "model",
        "bucket_width": "1d",
        "limit": "31",
    }
    if project is not None:
        params["project_ids[]"] = project
    seen = set()
    # HTTPSConnection uses a fixed origin and never follows redirects.
    with closing(HTTPSConnection("api.openai.com", timeout=30)) as client:
        while True:
            path = f"/v1/organization/{resource}?{urlencode(params)}"
            client.request("GET", path, headers={"Authorization": f"Bearer {key}"})
            with client.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(f"OpenAI {resource} returned HTTP {response.status}")
                page = json.load(response, parse_float=Decimal)
            yield from page["data"]
            if not page["has_more"]:
                return
            cursor = page.get("next_page")
            if not isinstance(cursor, str) or not cursor or cursor in seen:
                raise ValueError("OpenAI usage pagination returned a missing or repeated cursor")
            seen.add(cursor)
            params["page"] = cursor


def _columns(row: dict[str, Any], costs: bool) -> tuple[str, ...]:
    if costs:
        return row.get("line_item") or "unknown", str(row["amount"]["value"]), row["amount"]["currency"]
    counts = (str(row[k]) for k in ("num_model_requests", "input_tokens", "output_tokens"))
    return row.get("model") or "unknown", *counts


@app.command(help="Show daily OpenAI completions usage or billed costs. Requires OPENAI_ADMIN_KEY.")
def list(
    n: Annotated[int, typer.Option(help="Number of UTC days, including today.")] = 0,
    project_id: Annotated[str | None, typer.Option(help="Limit the report to this project.")] = None,
    costs: Annotated[bool, typer.Option("--costs", help="Show billed amounts by line item.")] = False,
) -> None:
    key = os.getenv("OPENAI_ADMIN_KEY")
    if not key:
        raise typer.BadParameter("Set OPENAI_ADMIN_KEY to read usage. Project API keys cannot access this report.")
    if (project_id is not None and not project_id.strip()) or (project_id is None and os.getenv("OPENAI_API_KEY")):
        raise typer.BadParameter("Supply --project-id or unset OPENAI_API_KEY for organization-wide reporting.")
    headers = ("Line item", "Amount", "Currency") if costs else ("Model", "Requests", "Input tokens", "Output tokens")
    scope = "Project" if project_id else "Organization"
    table = Table("Date (UTC)", *headers, title=f"{scope} {'costs' if costs else 'usage'}")
    for bucket in _buckets(key, n, project_id, costs):
        day = datetime.fromtimestamp(bucket["start_time"], timezone.utc).date().isoformat()
        for row in bucket["results"]:
            table.add_row(day, *_columns(row, costs))
    console.print(table)


if __name__ == "__main__":
    app()
