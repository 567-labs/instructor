from __future__ import annotations

import builtins
import time
from datetime import datetime
from typing import Annotated, Literal, cast, get_args

import typer
from rich.console import Console
from rich.table import Column, Table
from rich.text import Text

from instructor import _optional as sdk

client: sdk.openai.OpenAI | None = None
app = typer.Typer()
console = Console()


def _get_client() -> sdk.openai.OpenAI:
    global client
    if client is None:
        client = sdk.require("openai", "openai").OpenAI()
    return client


def generate_file_table(files: builtins.list[sdk.openai.types.FileObject]) -> Table:
    ref = Column("File ID", style="dim")
    size = Column("Size (bytes)", justify="right")
    table = Table(ref, size, "Creation Time", "Filename", "Purpose", title="OpenAI Files")
    for file in files:
        created = str(datetime.fromtimestamp(file.created_at))
        table.add_row(file.id, str(file.bytes), created, Text(file.filename), file.purpose)

    return table


def get_files() -> builtins.list[sdk.openai.types.FileObject]:
    # Iterating the page follows the cursor across every page.
    return sorted(_get_client().files.list(), key=lambda f: f.created_at, reverse=True)


def get_file_status(file_id: str) -> str:
    # Recent SDKs deprecate status. A retrievable file can omit it.
    return getattr(_get_client().files.retrieve(file_id), "status", None) or "available"


def _wait(ref: str, poll: int, *, accept_pending: bool = False) -> None:
    with console.status("Monitoring file processing...") as progress:
        while True:
            state = get_file_status(ref)
            progress.update(f"File {ref}: {state}")
            if state == "error":
                console.log(f"File {ref} failed processing.", style="red")
                raise typer.Exit(1)
            if state in ("processed", "available") or (accept_pending and state == "pending"):
                return
            time.sleep(poll)


_ID = Annotated[str, typer.Argument(help="File ID")]
_Purpose = Literal["user_data", "batch", "vision", "evals", "assistants"]


@app.command(help="Upload a file and wait for processing.")
def upload(filepath: str, purpose: str = "user_data", poll: int = 5) -> None:
    if purpose not in get_args(_Purpose):
        raise typer.BadParameter(f"Choose one of {', '.join(get_args(_Purpose))}.", param_hint="--purpose")
    with open(filepath, "rb") as body:
        ref = _get_client().files.create(file=body, purpose=cast(_Purpose, purpose)).id
    _wait(ref, poll)
    console.log(f"File {ref} uploaded successfully!", style="green")


@app.command(help="Download a file from OpenAI's servers.")
def download(file_id: _ID, output: str) -> None:
    from instructor.batch.providers.base import _atomic_result_file
    from instructor.batch.providers.openai import _download

    with console.status(f"Downloading file {file_id}..."), _atomic_result_file(output, preserve_mode=True) as file:
        _download(_get_client(), file_id, file)
    console.log(f"File {file_id} downloaded successfully!", style="green")


@app.command(help="Delete a file from OpenAI's servers.")
def delete(file_id: _ID) -> None:
    sdk_client = _get_client()
    with console.status(f"Deleting file {file_id}..."):
        try:
            sdk_client.files.delete(file_id)
        except Exception as exc:
            console.log(f"Error deleting file {file_id}: {exc}", style="red")
            raise typer.Exit(1) from exc
        console.log(f"Deleting file {file_id} succeeded.", style="green")


@app.command(help="Monitor the status of a file.")
def status(file_id: _ID) -> None:
    _wait(file_id, 5, accept_pending=True)


@app.command(help="List the files on OpenAI's servers.")
def list() -> None:
    console.log(generate_file_table(get_files()))
