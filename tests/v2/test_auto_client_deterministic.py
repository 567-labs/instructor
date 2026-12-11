from __future__ import annotations

import builtins
import sys
from types import ModuleType
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from hypothesis import given, settings, strategies as st

from instructor import Mode, Provider
from instructor.cache import AutoCache
from instructor.v2 import auto_client
from instructor.v2.core.errors import ConfigurationError
from tests.coverage.client_cleanup import close_provider_client


@given(
    provider=st.sampled_from(auto_client.supported_providers),
    model=st.text(alphabet="awsX3:./é", min_size=1),
    asynchronous=st.booleans(),
)
def test_provider_dispatch_splits_only_once(provider: str, model: str, asynchronous: bool) -> None:
    """da354242, ddc099e9, b2237221, ee3fa1cf. Slashes inside model names are significant."""
    builder = Mock()
    cache = AutoCache()
    with patch.dict(auto_client._PROVIDER_BUILDERS, {provider: builder}):
        result = auto_client.from_provider(
            f"{provider}/{model}",
            async_client=asynchronous,
            mode=Mode.JSON_SCHEMA,
            api_key="secret",
            cache=cache,
            timeout=30,
        )
        assert result is builder.return_value
        builder.assert_called_once_with(
            provider=provider,
            model_name=model,
            async_client=asynchronous,
            mode=Mode.JSON_SCHEMA,
            api_key="secret",
            kwargs={"timeout": 30, "cache": cache},
            provider_info={"provider": provider, "operation": "initialize"},
        )
        for malformed in (provider, provider + "/", "/" + model):
            with pytest.raises(ConfigurationError, match="Model string must be in format"):
                auto_client.from_provider(malformed)
        with pytest.raises(ConfigurationError, match="Unsupported provider"):
            auto_client.from_provider(f"{provider.upper()}/{model}")
        assert builder.call_count == 1


@given(model=st.text(alphabet="aB3.:/-", min_size=1), asynchronous=st.booleans())
def test_google_builder_preserves_explicit_model(model, asynchronous):
    with patch("google.genai.Client") as sdk, patch("instructor.from_genai") as wrap:
        auto_client._build_google(
            provider="google",
            model_name="fallback",
            async_client=asynchronous,
            mode=None,
            api_key="local",
            kwargs={"model": model},
            provider_info={},
        )
    wrap.assert_called_once_with(sdk.return_value, model=model, mode=Mode.TOOLS, use_async=asynchronous)


def test_from_provider_rejects_unknown_provider() -> None:
    with pytest.raises(ConfigurationError, match="Unsupported provider: mystery"):
        auto_client.from_provider("mystery/model")


@given(name=st.text(alphabet="xyz012.", min_size=1, max_size=16))
@settings(max_examples=32)
def test_unrelated_transport_imports_propagate(name: str) -> None:
    """069699b9. Driver imports can fail even when an SDK is installed."""
    exc = ModuleNotFoundError(name="transport." + name)
    for target, provider in [("openai.OpenAI", "openai"), ("boto3.client", "bedrock")]:
        with patch(target, side_effect=exc), pytest.raises(ModuleNotFoundError) as err:
            auto_client.from_provider(provider + "/model")
        assert err.value is exc


@given(
    host=st.text(alphabet="abcdef", min_size=1, max_size=10),
    timeout=st.integers(0, 3600),
    async_client=st.booleans(),
    sample=st.integers(0, 100),
)
@settings(max_examples=32)
def test_sdk_options_and_request_options_are_disjoint(host: str, timeout: int, async_client: bool, sample: int) -> None:
    """09023376, 793055c3, 36248975. Keep constructor options private."""
    endpoint = f"https://{host}.invalid/v1"
    target = "openai.AsyncOpenAI" if async_client else "openai.OpenAI"
    with patch(target) as sdk, patch("instructor.from_openai") as wrap:
        auto_client.from_provider(
            "openai/model",
            async_client=async_client,
            api_key="private",
            base_url=endpoint,
            timeout=timeout,
            temperature=sample / 100,
        )
        sdk.assert_called_once_with(api_key="private", base_url=endpoint, timeout=timeout)
        wrap.assert_called_once_with(sdk.return_value, model="model", mode=Mode.TOOLS, temperature=sample / 100)


def test_build_openai_compatible_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANYSCALE_API_KEY", raising=False)

    with pytest.raises(ConfigurationError, match="ANYSCALE_API_KEY is not set"):
        auto_client._build_openai_compatible(
            provider="anyscale",
            model_name="llama",
            async_client=False,
            mode=None,
            api_key=None,
            kwargs={},
            provider_info={"provider": "anyscale", "operation": "initialize"},
            env_var="ANYSCALE_API_KEY",
            default_base_url="https://api.endpoints.anyscale.com/v1",
            factory_name="from_anyscale",
        )


@pytest.mark.parametrize("async_client", [False, True])
def test_build_openai_avoids_legacy_httpx_and_preserves_import_errors(
    monkeypatch: pytest.MonkeyPatch, async_client: bool
) -> None:
    openai_module = ModuleType("openai")

    real_import = builtins.__import__

    def reject_legacy_httpx(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "httpx":
            raise AssertionError("_build_openai must not import legacy httpx")
        return real_import(name, *args, **kwargs)

    class FakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            raise ImportError("Using SOCKS proxy, but socksio is not installed.")

    openai_module.__dict__.update(OpenAI=FakeClient, AsyncOpenAI=FakeClient)
    monkeypatch.setitem(sys.modules, "openai", openai_module)
    monkeypatch.setattr(builtins, "__import__", reject_legacy_httpx)
    with pytest.raises(ImportError, match="socksio"):
        auto_client.from_provider("openai/gpt-5", async_client=async_client, api_key="test-key")


@pytest.mark.parametrize(
    ("model", "mode"), [("anthropic.claude-3-7-sonnet", Mode.TOOLS), ("amazon.titan-text", Mode.MD_JSON)]
)
def test_build_bedrock_chooses_default_mode_from_model_name(monkeypatch, model, mode):
    constructor, wrap = Mock(), Mock()
    monkeypatch.setattr("boto3.client", constructor)
    monkeypatch.setattr("instructor.v2.providers.bedrock.client.from_bedrock", wrap)
    auto_client.from_provider(f"bedrock/{model}")
    assert constructor.call_args.args == ("bedrock-runtime",)
    assert wrap.call_args.kwargs["mode"] == mode


_TOOL_FAMILIES = (
    "llama3.1",
    "llama3.2",
    "llama4",
    "mistral-nemo",
    "firefunction-v2",
    "command-a",
    "command-r",
    "qwen2.5",
    "qwen3",
    "devstral",
)


@given(family=st.sampled_from((*_TOOL_FAMILIES, "phi4-mini", "llama3x1", "qwen2-5")), key=st.none() | st.just("sec"))
@settings(max_examples=15)
def test_ollama_keys_and_tagged_model_families(family, key, asynchronous):
    model = f"ollama/namespace/{family.upper()}:8b"
    client = auto_client.from_provider(model, async_client=asynchronous, api_key=key)
    assert client.client is not None
    try:
        assert client.mode is (Mode.TOOLS if family in _TOOL_FAMILIES else Mode.JSON)
        assert client.client.api_key == (key or "ollama")
        assert client.client.base_url.host == "localhost"
    finally:
        close_provider_client(client.client, async_client=asynchronous)


@pytest.mark.parametrize("provider", ["cohere", "fireworks"])
def test_obsolete_sdk_reports_missing_client_type(monkeypatch, provider, asynchronous):
    monkeypatch.setitem(sys.modules, provider, ModuleType(provider))
    symbol = ("Async" if asynchronous else "") + ("ClientV2" if provider == "cohere" else "Fireworks")
    with pytest.raises(ConfigurationError, match=rf"Upgrade the {provider} SDK.*{symbol}"):
        auto_client.from_provider(f"{provider}/model", async_client=asynchronous)


def test_ollama_credentials_and_headers_stay_out_of_requests():
    provider = "ollama"
    client = auto_client.from_provider(
        f"{provider}/model",
        api_key="test",
        base_url="https://example.invalid/v1",
        default_headers={"X-Private": "test-only"},
        max_tokens=42,
    )
    assert client.client is not None
    try:
        assert client.client.default_headers["X-Private"] == "test-only"
        assert str(client.client.base_url).rstrip("/") == "https://example.invalid/v1"
        assert client.kwargs["max_tokens"] == 42
        assert not {"default_headers", "base_url", "api_key"}.intersection(client.kwargs)
    finally:
        client.client.close()


async def test_litellm_model_and_credentials_reach_the_completion(monkeypatch, asynchronous):
    import litellm

    from tests.coverage._openai import value_reply
    from tests.coverage._streams import resolve
    from tests.v2._answers import Value

    create = (AsyncMock if asynchronous else Mock)(spec_set=[], return_value=value_reply(7))
    monkeypatch.setattr(litellm, "acompletion" if asynchronous else "completion", create)
    client = auto_client.from_provider(
        "litellm/openai/local", mode=Mode.JSON, async_client=asynchronous, api_key="secret"
    )
    assert "api_key" not in client.kwargs
    for override in ({}, {"model": "other"}):
        result = await resolve(client.create(response_model=Value, messages=[], **override), asynchronous)
        assert result.value == 7
        assert create.call_args.kwargs["model"] == override.get("model", "openai/local")
        assert create.call_args.kwargs["api_key"] == "secret"


@pytest.mark.parametrize("provider", [*auto_client.OPENAI_ENDPOINTS, Provider.OLLAMA])
def test_omitted_url_never_reroutes_gateway_credentials(provider, monkeypatch, asynchronous):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.invalid")
    sdk = auto_client.from_provider(
        f"{provider.value}/local", async_client=asynchronous, base_url=None, api_key="placeholder"
    ).client
    endpoint = auto_client.OPENAI_ENDPOINTS.get(provider)
    try:
        expected = endpoint.base_url if endpoint else "http://localhost:11434/v1"
        assert str(sdk.base_url).rstrip("/") == expected.rstrip("/")
    finally:
        close_provider_client(sdk, async_client=asynchronous)
