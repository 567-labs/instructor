"""Opt-in live extraction for providers with test models."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

import pytest
from pydantic import BaseModel

import instructor
from instructor import Mode
from instructor.v2 import Provider
from instructor.v2.core.provider_specs import PROVIDER_SPECS
from tests.coverage._streams import resolve
from tests.llm.shared_config import model_for


class Answer(BaseModel):
    """Simple answer model."""

    answer: float


class Weather(BaseModel):
    """Weather tool."""

    location: str
    units: Literal["imperial", "metric"]


class GoogleSearch(BaseModel):
    """Search tool."""

    query: str


LIVE_SPECS = {
    provider: spec for provider, spec in PROVIDER_SPECS.items() if spec.provider_string is not None and spec.basic_modes
}


@pytest.mark.parametrize(
    ("provider", "mode", "asynchronous"),
    [
        pytest.param(provider, mode, asynchronous, id=f"{provider.value}-{mode.name}-{direction}")
        for provider, config in LIVE_SPECS.items()
        for direction, asynchronous, modes in (("sync", False, config.basic_modes), ("async", True, config.async_modes))
        for mode in modes
    ],
)
@pytest.mark.llm
async def test_mode_extraction(own_sdk, provider: Provider, mode: Mode, asynchronous: bool):
    model = model_for(LIVE_SPECS[provider].aliases[0])
    options: dict[str, Any] = {"max_completion_tokens" if provider == Provider.OPENAI else "max_tokens": 1000}
    client = instructor.from_provider(model, mode=mode, async_client=asynchronous)
    assert isinstance(client, instructor.Instructor)
    await own_sdk(client.client)
    call = client.create(
        response_model=Answer, messages=[{"role": "user", "content": "What is 2 + 2? Reply with a number."}], **options
    )
    response = await resolve(call, asynchronous)
    assert isinstance(response, Answer)
    assert response.answer == 4.0


@pytest.mark.llm(provider="anthropic")
async def test_anthropic_parallel_tools_extraction(own_sdk):
    """Test PARALLEL_TOOLS mode extraction (Anthropic-specific)."""
    client = instructor.from_provider(model_for("anthropic"), mode=Mode.PARALLEL_TOOLS)
    await own_sdk(client.client)
    response = client.chat.completions.create(
        response_model=Iterable[Weather | GoogleSearch],
        messages=[
            {"role": "system", "content": "You must always use tools. Use them simultaneously when appropriate."},
            {"role": "user", "content": "Get weather for San Francisco and search for Python tutorials."},
        ],
        max_tokens=1000,
    )

    result = list(response)
    assert len(result) >= 1
    assert all(isinstance(r, (Weather, GoogleSearch)) for r in result)
