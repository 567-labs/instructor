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
_REPORTS = {
    False: ("usage/completions", "model", ("Model", "Requests", "Input tokens", "Output tokens")),
    True: ("costs", "line_item", ("Line item", "Amount", "Currency")),
}


def _buckets(key: str, days: int, project: str | None, costs: bool) -> Iterator[dict[str, Any]]:
    end = int(datetime.now(timezone.utc).timestamp())
    start = (end // 86400 - max(1, days) + 1) * 86400
    resource, group, _ = _REPORTS[costs]
    params = {"start_time": start, "end_time": end + 1, "group_by[]": group, "bucket_width": "1d", "limit": 31}
    if project is not None:
        params["project_ids[]"] = project
    seen = {""}  # The first page has no cursor.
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
            match bool(page["has_more"]), page.get("next_page"):
                case False, _:
                    return
                case True, str(cursor) if cursor not in seen:
                    seen.add(cursor)
                    params["page"] = cursor
                case _:
                    raise ValueError("OpenAI usage pagination returned a missing or repeated cursor")


def _columns(row: dict[str, Any], costs: bool) -> tuple[str, ...]:
    if costs:
        return str(row["amount"]["value"]), row["amount"]["currency"]
    return tuple(str(row[k]) for k in ("num_model_requests", "input_tokens", "output_tokens"))


@app.command(help="Show daily OpenAI completions usage or billed costs. Requires OPENAI_ADMIN_KEY.")
def list(
    n: Annotated[int, typer.Option(help="Number of UTC days, including today.")] = 0,
    project_id: Annotated[str | None, typer.Option(help="Limit the report to this project.")] = None,
    costs: Annotated[bool, typer.Option("--costs", help="Show billed amounts by line item.")] = False,
) -> None:
    key = os.getenv("OPENAI_ADMIN_KEY")
    if not key:
        raise typer.BadParameter("Set OPENAI_ADMIN_KEY to read usage. Project API keys cannot access this report.")
    match project_id:
        case None if not os.getenv("OPENAI_API_KEY"):
            scope = "Organization"
        case str() if project_id.strip():
            scope = "Project"
        case _:
            raise typer.BadParameter("Supply --project-id or unset OPENAI_API_KEY for organization-wide reporting.")
    resource, group, headers = _REPORTS[costs]
    table = Table("Date (UTC)", *headers, title=f"{scope} {resource.partition('/')[0]}")
    for bucket in _buckets(key, n, project_id, costs):
        day = datetime.fromtimestamp(bucket["start_time"], timezone.utc).date().isoformat()
        for row in bucket["results"]:
            table.add_row(day, row.get(group) or "unknown", *_columns(row, costs))
    console.print(table)


if __name__ == "__main__":
    app()
