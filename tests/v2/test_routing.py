"""Both Anthropic factories select the same wrapper without making a request."""

import pytest

import instructor
from tests.coverage.client_cleanup import clear_proxy_environment


@pytest.mark.parametrize("route", ["model", "explicit-mode", "sdk"])
async def test_anthropic_routes(monkeypatch, own_sdk, route, asynchronous):
    anthropic = pytest.importorskip("anthropic")
    clear_proxy_environment(monkeypatch)
    if route == "sdk":
        cls = anthropic.AsyncAnthropic if asynchronous else anthropic.Anthropic
        native = cls(api_key="local-only")
        await own_sdk(native)
        client = instructor.from_anthropic(native)
        assert client.client is native
    else:
        mode = instructor.Mode.TOOLS if route == "explicit-mode" else None
        client = instructor.from_provider(
            "anthropic/claude-test", api_key="local-only", async_client=asynchronous, mode=mode
        )
        await own_sdk(client.client)
    assert isinstance(client, instructor.Instructor)
    assert isinstance(client, instructor.AsyncInstructor) == asynchronous
    assert client.mode is instructor.Mode.TOOLS and client.provider is instructor.Provider.ANTHROPIC
