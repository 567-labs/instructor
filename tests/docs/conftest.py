import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.getgroup("docs").addoption(
        "--run-doc-examples", action="store_true", help="Run selected concepts examples using real API keys."
    )
