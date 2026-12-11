"""Registry checks and opt-in live extraction for providers with test models."""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any, Literal

import pytest
from pydantic import BaseModel

import instructor
from instructor import Mode
from instructor._optional import _available
from instructor.core.exceptions import InstructorRetryException
from instructor.v2 import Provider, mode_registry
from tests.coverage._streams import resolve
from tests.llm.shared_config import credential
from tests.v2.provider_matrix import TEST_PROVIDER_SPECS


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
    provider: spec
    for provider, spec in TEST_PROVIDER_SPECS.items()
    if spec.provider_string is not None and spec.basic_modes
}


@pytest.mark.parametrize("provider,mode", [(p, m) for p, spec in LIVE_SPECS.items() for m in spec.supported_modes])
def test_mode_is_registered(provider: Provider, mode: Mode):
    """Verify each mode is registered in the v2 registry."""
    sdk = LIVE_SPECS[provider].sdk_module
    if not _available(sdk):
        pytest.skip(f"{sdk} is not installed")
    assert mode_registry.is_registered(provider, mode)

    handlers = mode_registry.get_handlers(provider, mode)
    assert handlers.request_handler is not None
    assert handlers.reask_handler is not None
    assert handlers.response_parser is not None


def _live_model(provider: Provider) -> str:
    spec = LIVE_SPECS[provider]
    key = credential(provider)
    if not os.getenv(key):
        pytest.skip(f"{key} environment variable not set")
    if not _available(spec.sdk_module):
        pytest.skip(f"{spec.sdk_module} package is not installed")
    assert spec.provider_string is not None
    return spec.provider_string


def _skip_on_provider_quota(provider: Provider, exc: Exception) -> None:
    """Skip tests when provider quota limits prevent execution."""
    if os.environ.get("CI") or os.environ.get("INSTRUCTOR_STRICT_PROVIDER_TESTS"):
        return
    if provider == Provider.GENAI and isinstance(exc, InstructorRetryException) and "RESOURCE_EXHAUSTED" in str(exc):
        pytest.skip("GenAI quota exhausted for this environment")
    if provider == Provider.OPENAI and isinstance(exc, InstructorRetryException) and "Connection error" in str(exc):
        pytest.skip("OpenAI connectivity is unavailable in this environment")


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
    model = _live_model(provider)
    options: dict[str, Any] = {"max_completion_tokens" if provider == Provider.OPENAI else "max_tokens": 1000}
    client = instructor.from_provider(model, mode=mode, async_client=asynchronous)
    assert isinstance(client, instructor.Instructor)
    await own_sdk(client.client)
    try:
        call = client.chat.completions.create(
            response_model=Answer,
            messages=[{"role": "user", "content": "What is 2 + 2? Reply with a number."}],
            **options,
        )
        response = await resolve(call, asynchronous)
    except InstructorRetryException as exc:
        _skip_on_provider_quota(provider, exc)
        raise

    assert isinstance(response, Answer)
    assert response.answer == 4.0


@pytest.mark.llm
async def test_anthropic_parallel_tools_extraction(own_sdk):
    """Test PARALLEL_TOOLS mode extraction (Anthropic-specific)."""
    client = instructor.from_provider(_live_model(Provider.ANTHROPIC), mode=Mode.PARALLEL_TOOLS)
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


def test_anthropic_reasoning_tools_normalizes_in_v2():
    """Legacy reasoning mode remains accepted through Anthropic tools mode."""
    assert mode_registry.is_registered(Provider.ANTHROPIC, Mode.ANTHROPIC_REASONING_TOOLS)
