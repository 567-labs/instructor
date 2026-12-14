"""Entry point for the optional command-line interface."""


def main() -> None:
    from importlib.util import find_spec

    if find_spec("typer") is None:
        from instructor._optional import install_hint

        raise SystemExit(f"The Instructor command requires the cli extra. {install_hint('cli')}")
    from .cli import app

    app()
