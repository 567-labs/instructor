"""Anthropic factory routing requires an SDK but makes no API calls."""

from typing import Any

import pytest

import instructor
from instructor.v2.core.client import AsyncInstructor, Instructor
from tests.coverage.client_cleanup import clear_proxy_environment, close_provider_client


@pytest.mark.parametrize(
    ("options", "asynchronous"),
    [
        pytest.param({}, False, id="sync"),
        pytest.param({"async_client": True}, True, id="async"),
        pytest.param({"mode": instructor.Mode.TOOLS}, False, id="explicit-mode"),
    ],
)
def test_from_provider_routes_to_v2(monkeypatch: pytest.MonkeyPatch, options: dict[str, Any], asynchronous: bool):
    pytest.importorskip("anthropic")
    clear_proxy_environment(monkeypatch)
    client = instructor.from_provider("anthropic/claude-test", api_key="local-only", **options)
    try:
        assert isinstance(client, Instructor)
        assert isinstance(client, AsyncInstructor) == asynchronous
        assert client.mode is instructor.Mode.TOOLS
        assert client.provider is instructor.Provider.ANTHROPIC
    finally:
        close_provider_client(client.client, async_client=asynchronous)


def test_top_level_from_anthropic_routes_to_v2(monkeypatch: pytest.MonkeyPatch, asynchronous: bool):
    anthropic = pytest.importorskip("anthropic")
    clear_proxy_environment(monkeypatch)
    factory = anthropic.AsyncAnthropic if asynchronous else anthropic.Anthropic
    native = factory(api_key="local-only")
    try:
        client = instructor.from_anthropic(native)
        assert isinstance(client, Instructor)
        assert isinstance(client, AsyncInstructor) == asynchronous
        assert client.client is native
        assert client.provider is instructor.Provider.ANTHROPIC
    finally:
        close_provider_client(native, async_client=asynchronous)
