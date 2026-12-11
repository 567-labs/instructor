from typing import Annotated

import typer
from typer import Typer, launch

from instructor.cli import batch, files, usage
from instructor.cli import deprecated_hub as hub

app: Typer = typer.Typer()

app.add_typer(files.app, name="files", help="Manage files on OpenAI's servers")
app.add_typer(usage.app, name="usage", help="Check OpenAI API usage data")
app.add_typer(hub.app, name="hub", help="[DEPRECATED] The instructor hub is no longer available")
app.add_typer(batch.app, name="batch", help="Manage OpenAI, Anthropic and Mistral batches")


@app.command()
def docs(query: Annotated[str | None, typer.Argument(help="Search the documentation")] = None) -> None:
    """Open the Instructor documentation."""
    from urllib.parse import urlencode

    search = "?" + urlencode({"q": query}) if query else ""
    launch(f"https://python.useinstructor.com/{search}")


if __name__ == "__main__":
    app()
