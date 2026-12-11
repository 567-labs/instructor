"""Inspect, submit and export provider batches."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from datetime import datetime
from importlib import import_module
from typing import TYPE_CHECKING, Annotated

import typer
from rich.console import Console
from rich.table import Table

from instructor._deprecations import warn_deprecated
from instructor._factory import split_model
from instructor.models import _EXAMPLES

if TYPE_CHECKING:
    from instructor.batch import BatchJobInfo

app = typer.Typer()
console = Console()
_COUNTS = {
    "openai": ("completed", "failed", "total"),
    "anthropic": ("succeeded", "errored", "processing"),
    "mistral": ("succeeded", "failed", "total"),
}
PROVIDER_MODEL_MAP = {name: _EXAMPLES[name] for name in _COUNTS}
PROVIDER_API_KEYS = {p: f"{p.upper()}_API_KEY" for p in PROVIDER_MODEL_MAP}

_Provider = Annotated[str, typer.Option(help="openai, anthropic or mistral")]
_Model = Annotated[str, typer.Option(help="Model in provider/model-name format")]
_Legacy = Annotated[bool | None, typer.Option(help="Deprecated. Select Anthropic with --provider or --model.")]
_Id = Annotated[str, typer.Option(help="Provider batch ID")]
_DEFAULT = PROVIDER_MODEL_MAP["openai"]
_COLORS = {"pending": "yellow", "processing": "blue", "completed": "green"}


def _select(value: str, legacy: bool | None) -> str:
    if legacy is not None:
        warn_deprecated("--use-anthropic is deprecated. Specify the provider directly.")
    if legacy:
        return PROVIDER_MODEL_MAP["anthropic"] if "/" in value else "anthropic"
    return value


def _duration(job: BatchJobInfo) -> str:
    start, end = job.timestamps.started_at, job.timestamps.completed_at
    if start and not end and job.status == "processing":
        end = datetime.now(start.tzinfo)
    if not start or not end or (start.utcoffset() is None) != (end.utcoffset() is None):
        return "N/A"
    minutes = (end - start).total_seconds() / 60
    return f"{int(minutes)}m" if minutes < 60 else f"{minutes / 60:.1f}h"


def generate_table(batch_jobs: list[BatchJobInfo], provider: str, full_id: bool = False) -> Table:
    table = Table(title=f"{provider.title()} Batch Jobs")
    table.add_column("Batch ID", style="dim", max_width=None if full_id else 20, no_wrap=not full_id, overflow="fold")
    table.add_column("Status", min_width=10)
    for name in ("Created", "Started", "Duration"):
        table.add_column(name, style="dim")
    counts = _COUNTS.get(provider, ())
    for key in counts:
        table.add_column(key.title(), justify="right")
    for job in batch_jobs:
        status = job.status.value
        job_id = job.id if full_id or len(job.id) <= 18 else job.id[:15] + "..."
        times = job.timestamps
        stamps = [t.strftime("%m/%d %H:%M") if t else "N/A" for t in (times.created_at, times.started_at)]
        table.add_row(
            job_id,
            f"[{_COLORS.get(status, 'red')}]{status}[/]",
            *stamps,
            _duration(job),
            *(str(getattr(job.request_counts, key) or 0) for key in counts),
        )
    return table


def get_jobs(limit: int = 10, provider: str = "openai") -> list[BatchJobInfo]:
    from instructor.batch.providers import get_provider

    if provider not in PROVIDER_MODEL_MAP:
        raise ValueError(f"Unsupported provider: {provider}")
    try:
        return get_provider(provider).list_batches(limit)
    except Exception as exc:
        console.print(f"Error listing {provider} batch jobs: {exc}", style="red")
        return []


def watch_table(render: Callable[[], Table], poll: int, screen: bool) -> None:
    from rich.live import Live

    with Live(render(), refresh_per_second=2, screen=screen) as table:
        while True:
            time.sleep(poll)
            table.update(render())


@app.command(name="list", help="See all existing batch jobs")
def watch(
    limit: Annotated[int, typer.Option(help="Number of jobs to show")] = 10,
    poll: Annotated[int, typer.Option(help="Seconds between updates")] = 10,
    screen: bool = False,
    live: bool = False,
    provider: _Provider = "openai",
    use_anthropic: _Legacy = None,
    full_id: Annotated[bool, typer.Option("--full-id", help="Show the entire ID")] = False,
) -> None:
    provider = _select(provider, use_anthropic)
    if (key := PROVIDER_API_KEYS.get(provider)) and not os.getenv(key):
        console.print(f"Error: {key} environment variable not set for {provider}", style="red")
        return

    def render() -> Table:
        return generate_table(get_jobs(limit, provider), provider, full_id)

    if live:
        watch_table(render, poll, screen)
    else:
        console.print(render())


@app.command(help="Create a batch job from a file")
def create_from_file(
    file_path: Annotated[str, typer.Option(help="Batch request file")],
    model: _Model = _DEFAULT,
    description: str = "Instructor batch job",
    completion_window: Annotated[str, typer.Option(help="OpenAI completion window")] = "24h",
    use_anthropic: _Legacy = None,
) -> None:
    from pydantic import BaseModel

    from instructor.batch import BatchProcessor

    model = _select(model, use_anthropic)
    try:
        processor = BatchProcessor(model, BaseModel)
        with console.status("Submitting batch job..."):
            job = processor.submit_batch(file_path, {"description": description}, completion_window=completion_window)
        console.print(f"Batch job created with ID: {job}", style="green")
        watch(limit=5, provider=processor.provider_name)
    except Exception as exc:
        console.print(f"Error creating batch job: {exc}", style="red")


def _change_job(provider: str, ref: str, *, cancel: bool) -> None:
    from instructor.batch.providers import get_provider

    action = "Cancelling" if cancel else "Deleting"
    try:
        backend = get_provider(provider)
        with console.status(f"{action} {provider} batch job..."):
            result = backend.cancel_batch(ref) if cancel else backend.delete_batch(ref)
        if "message" in result:
            console.print(result["message"])
            return
        state = "cancelled" if cancel else "deleted"
        console.print(f"Batch {ref} {state} successfully!", style="green")
        watch(limit=5, provider=provider)
    except NotImplementedError as exc:
        console.print(str(exc), style="yellow")
    except Exception as exc:
        console.print(f"Error {action.lower()} batch {ref}: {exc}", style="red")


@app.command(help="Cancel a batch job")
def cancel(batch_id: _Id, provider: _Provider = "openai", use_anthropic: _Legacy = None) -> None:
    _change_job(_select(provider, use_anthropic), batch_id, cancel=True)


@app.command(help="Delete a completed batch job")
def delete(batch_id: _Id, provider: _Provider = "openai") -> None:
    _change_job(provider, batch_id, cancel=False)


@app.command(help="Download the file associated with a batch job")
def download_file(
    batch_id: _Id,
    download_file_path: Annotated[str, typer.Option(help="Destination for the result file")],
    provider: _Provider = "openai",
) -> None:
    from instructor.batch.providers import get_provider

    try:
        get_provider(provider).download_results(batch_id, download_file_path)
        console.print(f"Results saved to: {download_file_path}", style="green")
    except Exception as exc:
        console.log(f"Error downloading file for {batch_id}: {exc}", style="red")


@app.command(help="Retrieve results from a batch job")
def results(
    batch_id: _Id, output_file: Annotated[str, typer.Option(help="Result file")], model: _Model = _DEFAULT
) -> None:
    download_file(batch_id, output_file, split_model(model)[0])


@app.command(help="Build a JSONL batch request file")
def create(
    messages_file: Annotated[str, typer.Option(help="JSONL conversations")],
    model: _Model = _DEFAULT,
    response_model: str = typer.Option(help="Dotted class path such as examples.User"),
    output_file: str = "batch_requests.jsonl",
    max_tokens: int = 1000,
    temperature: float = 0.1,
) -> None:
    from instructor.batch import BatchProcessor

    try:
        module, name = response_model.rsplit(".", 1)
        processor = BatchProcessor(model, getattr(import_module(module), name))
        with open(messages_file, encoding="utf-8") as source:
            rows = (json.loads(line) for line in source if line.strip())
            processor.create_batch_from_messages(rows, output_file, max_tokens, temperature)
        console.print(f"Submit with instructor batch create-from-file --model {model} --file-path {output_file}")
    except Exception as exc:
        console.log(f"Error creating batch: {exc}", style="red")
        raise typer.Exit(1) from exc
