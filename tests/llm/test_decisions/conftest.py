from __future__ import annotations

import os

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-decisions-live",
        action="store_true",
        default=False,
        help="Run paid TypeSafe/OpenRouter/OpenAI decisions contracts using configured keys.",
    )


@pytest.fixture(
    params=[("typesafe", "jev-latest"), ("openrouter", "typesafe/jev-1.13"), ("openai", "gpt-6-luna")],
    ids=lambda route: route[0],
)
def decisions_provider(request: pytest.FixtureRequest) -> tuple[str, str]:
    provider, default_model = request.param
    return provider, os.getenv(f"{provider.upper()}_DECISIONS_MODEL") or default_model
