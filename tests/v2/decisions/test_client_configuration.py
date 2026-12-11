"""Decision routing contracts independent of provider SDKs and services."""

from __future__ import annotations

from contextlib import AsyncExitStack
from typing import Any, get_type_hints

import httpx
import pytest
from hypothesis import example, given, settings, strategies as st

import instructor
from instructor.cache import AutoCache
from instructor.decisions.client import AsyncDecisionsClient, DecisionsClient
from tests.v2.decisions._routes import ROUTES


@pytest.mark.parametrize("provider,model,url", ROUTES)
@given(timeout=st.floats(0.01, 300))
@example(timeout=None)
@example(timeout=...)
@settings(max_examples=6)
async def test_owned_client_honors_provider_and_timeout_and_closes(asynchronous, provider, model, url, timeout):
    """63026075. An omitted timeout gets a default. Explicit None means unlimited."""
    options = {} if timeout is ... else {"timeout": timeout}
    with pytest.MonkeyPatch.context() as env:
        env.delenv("OPENAI_API_KEY", raising=False)
        env.setenv(f"{provider.upper()}_API_KEY", "decision-only-key")
        client = instructor.from_provider(
            f"{provider}/{model}", mode=instructor.Mode.DECISIONS, async_client=asynchronous, **options
        )
    async with AsyncExitStack() as stack:
        if asynchronous:
            assert isinstance(client, AsyncDecisionsClient)
            await stack.enter_async_context(client)
        else:
            assert isinstance(client, DecisionsClient)
            stack.enter_context(client)
        assert (client.model, client.endpoint) == (model, url)
        assert client._client.timeout == httpx.Timeout(60.0 if timeout is ... else timeout)
        assert not client._client.is_closed
    assert client._client.is_closed


@pytest.mark.parametrize("provider,model,_", ROUTES)
async def test_credentials_and_transport_must_match_the_requested_provider(
    monkeypatch, http_client, asynchronous, provider, model, _
):
    route = f"{provider}/{model}"
    for name, _, _ in ROUTES:
        monkeypatch.setenv(f"{name.upper()}_API_KEY", "wrong-provider-key")
    key = f"{provider.upper()}_API_KEY"
    monkeypatch.delenv(key)
    with pytest.raises(ValueError, match=f"Set {key} or pass api_key"):
        instructor.from_provider(route, mode=instructor.Mode.DECISIONS, async_client=asynchronous)
    with pytest.raises(TypeError, match="require.*httpx"):
        instructor.from_provider(
            route, mode=instructor.Mode.DECISIONS, async_client=not asynchronous, api_key="key", http_client=http_client
        )


@pytest.mark.parametrize("provider", ["anthropic", "unknown"])
def test_unsupported_decisions_provider_is_rejected(provider):
    with pytest.raises(ValueError, match="Decisions mode does not support provider"):
        instructor.from_provider(f"{provider}/test-model", mode=instructor.Mode.DECISIONS, api_key="key")


@pytest.mark.parametrize("option", ["stream", "max_retries", "hooks", "base_url"])
def test_unsupported_decisions_options_are_not_silently_ignored(option):
    options: dict[str, Any] = {option: True}
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{option}'"):
        instructor.from_provider("typesafe/jev-latest", mode=instructor.Mode.DECISIONS, api_key="key", **options)


def test_decisions_cache_is_explicitly_rejected():
    with pytest.raises(TypeError, match="unexpected keyword argument 'cache'"):
        instructor.from_provider(
            "typesafe/jev-latest", mode=instructor.Mode.DECISIONS, api_key="key", cache=AutoCache()
        )


def test_public_factory_return_types_are_runtime_resolvable():
    hints = get_type_hints(instructor.from_provider)
    assert DecisionsClient in hints["return"].__args__
    assert AsyncDecisionsClient in hints["return"].__args__


def test_alternate_httpx_generation_keeps_borrowed_and_owned_transports_separate(monkeypatch):
    from instructor.decisions import client as sdk

    http2 = pytest.importorskip("httpx2")
    with http2.Client(trust_env=False) as borrowed:
        with DecisionsClient("local", "https://example.invalid", "test", borrowed) as wrapped:
            assert wrapped._client is borrowed
        assert not borrowed.is_closed
    monkeypatch.setattr(sdk, "find_spec", lambda name: name == "httpx2" or None)
    with DecisionsClient("local", "https://example.invalid", "test") as wrapped:
        owned = wrapped._client
        assert isinstance(owned, http2.Client)
    assert owned.is_closed
