"""Entry point for the optional command-line interface."""


def main() -> None:
    from importlib.util import find_spec

    if find_spec("typer") is None:
        raise SystemExit("Install 'instructor[cli]' to use the Instructor command.")
    from .cli import app

    app()
