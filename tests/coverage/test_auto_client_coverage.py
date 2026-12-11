from __future__ import annotations

import builtins
import importlib
import logging
import os
import re
import sys
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, nullcontext
from functools import partial, partialmethod
from importlib.metadata import metadata
from typing import Any
from unittest.mock import AsyncMock, Mock, call

import pytest
from hypothesis import given, settings, strategies as st

from instructor import AsyncInstructor, Instructor, Mode
from instructor.v2 import auto_client
from instructor.v2.core.errors import ConfigurationError, ModeError
from instructor.v2.core.provider_specs import ALIAS_TO_PROVIDER, PROVIDER_SPECS
from tests.coverage._streams import resolve
from tests.coverage.client_cleanup import (
    clear_proxy_environment,
    close_idle_event_loop,
    close_provider_client,
    ignore_fireworks_pydantic_warning,
)


def expected_provider_deprecation(provider: str) -> AbstractContextManager[Any]:
    if provider in {"vertexai", "generative-ai"}:
        return pytest.warns(DeprecationWarning, match=rf"The '{provider}' provider is deprecated\.")
    return nullcontext()


@pytest.fixture(autouse=True)
def isolated_provider_environment(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Iterator[None]:
    clear_proxy_environment(monkeypatch)
    if "provider" in request.fixturenames and request.getfixturevalue("provider") == "cerebras":
        from cerebras.cloud.sdk import AsyncCerebras, Cerebras

        for sdk in (Cerebras, AsyncCerebras):
            monkeypatch.setattr(sdk, "__init__", partialmethod(sdk.__init__, warm_tcp_connection=False))

    for name in list(os.environ):
        if name.endswith("_API_KEY") or name.startswith(("AZURE_OPENAI_", "DATABRICKS_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "unit")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "unit")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    yield

    close_idle_event_loop()


@pytest.fixture
def connect(request, asynchronous):
    def create(provider: str, **options: Any):
        with ignore_fireworks_pydantic_warning():
            wrapped = auto_client.from_provider(f"{provider}/local", async_client=asynchronous, **options)
        sdk = wrapped.client
        request.addfinalizer(partial(close_provider_client, sdk, async_client=asynchronous))
        assert type(wrapped) is (AsyncInstructor if asynchronous else Instructor)
        assert sdk is not None and callable(wrapped.create_fn)
        assert not {"default_headers", "base_url", "api_key", "credentials"}.intersection(wrapped.kwargs)
        return sdk, wrapped

    return create


@pytest.mark.parametrize("provider", ["cohere", "google", "bedrock", "groq", "writer", "mistral"])
def test_native_clients_and_registered_modes(connect, provider):
    opts: dict[str, Any] = {} if provider == "bedrock" else {"api_key": "test"}
    sdk, wrapped = connect(provider, **opts)
    assert type(sdk).__module__.startswith(PROVIDER_SPECS[ALIAS_TO_PROVIDER[provider]].sdk_module)
    if provider in ("groq", "writer", "mistral"):
        mode = Mode.MD_JSON if provider == "groq" else Mode.JSON_SCHEMA
        assert connect(provider, mode=mode, **opts)[1].mode is mode


def test_openai_settings_and_invalid_retries(connect, caplog):
    transport = {"timeout": 12, "default_headers": {"X-Test": "yes"}, "default_query": {"trace": "on"}}
    sdk, wrapped = connect(
        "openai",
        api_key="key",
        base_url="https://example.invalid/v1",
        organization="org-test",
        max_retries="4",
        **transport,
        _strict_response_validation=True,
        mode=Mode.JSON,
    )
    assert wrapped.mode is Mode.JSON and str(sdk.base_url) == "https://example.invalid/v1/"
    assert (sdk.organization, sdk.max_retries, sdk.timeout) == ("org-test", 4, 12)
    assert sdk.default_headers["X-Test"] == "yes" and sdk.default_query == {"trace": "on"}
    with pytest.raises(ValueError, match="invalid literal"):
        connect("openai", api_key="key", max_retries="invalid")
    assert "Error initializing openai client" in caplog.text


def test_azure_requires_credentials_and_an_endpoint(monkeypatch, connect):
    for key, value in {"AZURE_OPENAI_API_KEY": "secret", "AZURE_OPENAI_ENDPOINT": "https://azure.invalid"}.items():
        with pytest.raises(ConfigurationError, match=f"{key} is not set"):
            connect("azure_openai")
        monkeypatch.setenv(key, value)
    sdk, _ = connect("azure_openai", api_version="2025-01-01")
    assert type(sdk).__module__.startswith("openai.lib.azure")
    assert sdk.api_key == "secret" and sdk._api_version == "2025-01-01"
    assert connect("azure", api_key="override", azure_endpoint="https://explicit.invalid")[0].api_key == "override"


def test_anthropic_agent_and_default_token_limit(connect):
    sdk, default = connect("anthropic", api_key="key")
    assert sdk.default_headers["User-Agent"].startswith("instructor/") and default.kwargs["max_tokens"] == 4096
    custom = {"X-Private": "test-only"}
    url = "https://example.invalid/v1"
    sdk, limited = connect(
        "anthropic", api_key="key", max_tokens=32, mode=Mode.JSON, default_headers=custom, base_url=url
    )
    assert custom.items() <= sdk.default_headers.items()
    assert sdk.default_headers["User-Agent"].startswith("instructor/")
    assert str(sdk.base_url).rstrip("/") == url and limited.mode is Mode.JSON
    assert limited.kwargs["max_tokens"] == 32


def test_mistral_requires_explicit_or_environment_key(connect, monkeypatch):
    with pytest.raises(ValueError, match="MISTRAL_API_KEY is not set"):
        connect("mistral")
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    connect("mistral")


EXTRAS = {name.replace("_", "-") for name in metadata("instructor").get_all("Provides-Extra") or []}


@pytest.mark.parametrize("provider", ALIAS_TO_PROVIDER)
def test_import_failures_report_valid_installs_and_keep_private_payloads_out_of_logs(provider, monkeypatch, caplog):
    spec = PROVIDER_SPECS[ALIAS_TO_PROVIDER[provider]]
    module = {"bedrock": "boto3", "generative-ai": "google", "xai": "xai_sdk.sync.client"}.get(
        provider, spec.sdk_module or provider
    )
    failure: Exception = ModuleNotFoundError(name=module)

    def guard(load):
        def checked(name, *args, **kwargs):
            if name == module or name.startswith(module + "."):
                raise failure
            return load(name, *args, **kwargs)

        return checked

    monkeypatch.setattr(builtins, "__import__", guard(builtins.__import__))
    monkeypatch.setattr(importlib, "import_module", guard(importlib.import_module))
    with expected_provider_deprecation(provider), pytest.raises(ConfigurationError) as err:
        auto_client.from_provider(provider + "/model", api_key="key")
    message = str(err.value).lower()
    label = {"azure_openai": "azure openai", "generative-ai": "google genai", "bedrock": "aws bedrock"}.get(
        provider, provider
    )
    assert label in message and "pip install" in message
    if provider == "gemini":
        assert "google-generativeai" in message
    else:
        extra = re.search(r"instructor\[([\w-]+)\]", message)
        assert extra and extra[1].replace("_", "-") in EXTRAS

    caplog.clear()
    failure = RuntimeError("private payload")
    with expected_provider_deprecation(provider), pytest.raises(RuntimeError) as raised:
        auto_client.from_provider(provider + "/model", api_key="key")
    assert raised.value is failure and "private payload" not in caplog.text
    (record,) = [r for r in caplog.records if r.name == "instructor.auto_client" and r.levelno == logging.ERROR]
    assert f"Error initializing {provider} client" in record.message
    assert record.exc_info is None and record.funcName == auto_client._PROVIDER_BUILDERS[provider].__name__


def test_from_provider_rejects_an_unregistered_perplexity_mode() -> None:
    with pytest.raises(ModeError):
        auto_client.from_provider("perplexity/unit", mode=Mode.TOOLS, api_key="test-placeholder")


@pytest.fixture
def capture():
    return Mock()


def captured(wrap: Mock) -> tuple[Any, Mapping[str, Any]]:
    wrap.assert_called_once()
    (sdk,) = wrap.call_args.args
    return sdk, wrap.call_args.kwargs


@pytest.mark.parametrize(
    "provider,url",
    [
        ("anyscale", "https://api.endpoints.anyscale.com/v1"),
        ("together", "https://api.together.xyz/v1"),
        ("deepseek", "https://api.deepseek.com"),
        ("openrouter", "https://openrouter.ai/api/v1"),
        ("perplexity", "https://api.perplexity.ai"),
    ],
)
def test_gateway_settings(monkeypatch, connect, provider, url, asynchronous):
    import openai

    env = f"{provider.upper()}_API_KEY"
    with pytest.raises(ConfigurationError, match=env):
        connect(provider)
    monkeypatch.setenv(env, "env")
    custom: dict[str, Any] = {"api_key": "explicit", "base_url": "https://custom.invalid/v1", "mode": Mode.MD_JSON}
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.invalid")
    settings: list[dict[str, Any]] = [{}, {"base_url": None}, {"base_url": ""}, custom]
    for options in settings:
        sdk, client = connect(provider, max_tokens=41, default_headers={"X-Private": "private"}, **options)
        assert sdk.default_headers["X-Private"] == "private"
        assert isinstance(sdk, openai.AsyncOpenAI if asynchronous else openai.OpenAI)
        assert sdk.api_key == options.get("api_key", "env")
        assert str(sdk.base_url).rstrip("/") == (options.get("base_url") or url)
        assert client.mode is options.get("mode", Mode.MD_JSON if provider == "perplexity" else Mode.TOOLS)
        assert client.default_model == "local"
        assert client.kwargs["max_tokens"] == 41


@pytest.mark.parametrize("provider,module", [("cerebras", "cerebras.cloud.sdk"), ("fireworks", "fireworks.client")])
def test_cloud_sdk_credentials_and_defaults(provider, module, connect, asynchronous):
    with ignore_fireworks_pydantic_warning():
        sdk = importlib.import_module(module)
        client, wrapper = connect(provider, api_key="key", mode=Mode.JSON_SCHEMA, max_tokens=17)
    assert isinstance(client, getattr(sdk, ("Async" if asynchronous else "") + provider.capitalize()))
    assert getattr(client, "_client_v1", client).api_key == "key"
    assert wrapper.mode is Mode.JSON_SCHEMA
    assert wrapper.default_model == "local"
    assert wrapper.kwargs["max_tokens"] == 17


@pytest.mark.parametrize("provider,label", [("anthropic", "Anthropic"), ("xai", "xAI")])
def test_unavailable_factory(monkeypatch, provider, label):
    monkeypatch.setattr(f"instructor.v2.providers.{provider}.client.from_{provider}", None)
    with pytest.raises(ConfigurationError, match=f"Failed to import {label} provider"):
        auto_client.from_provider(f"{provider}/unit", api_key="test")


def test_vertex_project_and_model(monkeypatch, asynchronous):
    init, model, wrap = Mock(), Mock(), Mock()
    monkeypatch.setattr("vertexai.init", init)
    monkeypatch.setattr("vertexai.generative_models.GenerativeModel", model)
    monkeypatch.setattr("instructor.from_vertexai", wrap)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with expected_provider_deprecation("vertexai"), pytest.raises(ValueError, match="Project ID is required"):
        auto_client.from_provider("vertexai/test")
    options: dict[str, Any] = dict(project="project", location="europe-west1", credentials=object())
    with expected_provider_deprecation("vertexai"):
        auto_client.from_provider(
            "vertexai/test", async_client=asynchronous, mode=Mode.MD_JSON, max_tokens=23, **options
        )
    init.assert_called_once_with(**options)
    model.assert_called_once_with("test")
    wrap.assert_called_once_with(model.return_value, use_async=asynchronous, mode=Mode.MD_JSON, max_tokens=23)


@pytest.mark.parametrize("provider", ["google", "generative-ai"])
def test_google_legacy_alias_and_options(capture, monkeypatch, request, provider, asynchronous):
    from google import genai

    monkeypatch.setenv("GOOGLE_API_KEY", "env")
    monkeypatch.setattr("instructor.from_genai", capture)
    monkeypatch.setattr("instructor.v2.providers.genai.client.from_genai", capture)
    mode = Mode.GENAI_STRUCTURED_OUTPUTS if asynchronous else None
    with expected_provider_deprecation(provider):
        auto_client._build_google(
            provider=provider,
            model_name="orig",
            async_client=asynchronous,
            mode=mode,
            api_key=None,
            kwargs={"model": "override", "max_tokens": 23, "http_options": {"api_version": "v1beta"}},
            provider_info={},
        )
        client, options = captured(capture)
    request.addfinalizer(client.close)
    assert isinstance(client, genai.Client)
    assert client._api_client.api_key == "env"
    expected = {"model": "override", "max_tokens": 23, "mode": mode or Mode.TOOLS}
    if provider == "google" or asynchronous:
        expected["use_async"] = asynchronous
    assert options == expected

    monkeypatch.setattr(genai, "Client", Mock(side_effect=ImportError("socksio")))
    with expected_provider_deprecation(provider), pytest.raises(ImportError, match="^socksio$"):
        auto_client.from_provider(f"{provider}/model")


@pytest.mark.parametrize("key", [None, "unit"])
def test_gemini_configures_only_present_keys(capture, monkeypatch, caplog, key, asynchronous):
    sdk = Mock()
    monkeypatch.setitem(sys.modules, "google.generativeai", sdk)
    monkeypatch.setattr("instructor.v2.providers.gemini.client.from_gemini", capture)
    with caplog.at_level(logging.INFO, logger="instructor.auto_client"):
        auto_client.from_provider("gemini/model", api_key=key, async_client=asynchronous)
        client, options = captured(capture)
    assert sdk.configure.call_args_list == ([call(api_key=key)] if key else [])
    assert "API key provided" not in caplog.text
    sdk.GenerativeModel.assert_called_once_with("model")
    assert client is sdk.GenerativeModel.return_value
    assert options == {"mode": Mode.MD_JSON, "use_async": asynchronous}


@given(modern=st.booleans(), asynchronous=st.booleans(), name=st.text(min_size=1, max_size=24))
@settings(max_examples=20)
def test_both_mistral_layouts_preserve_model_and_options(modern, asynchronous, name):
    """36301bbb, 29119abb, a2b108a0. Chat and Batch prefer the same SDK v2 class over the v1 root."""
    from types import SimpleNamespace

    from instructor.batch.providers.mistral import _load_mistral_client_type

    class Legacy(SimpleNamespace):
        pass

    class Current(SimpleNamespace):
        pass

    capture = Mock()
    with pytest.MonkeyPatch.context() as ctx:
        ctx.setattr("instructor.v2.providers.mistral.client.from_mistral", capture)
        ctx.setitem(sys.modules, "mistralai.client", SimpleNamespace(Mistral=Current if modern else None))
        ctx.setitem(sys.modules, "mistralai", SimpleNamespace(Mistral=Legacy))
        auto_client.from_provider(
            f"mistral/{name}", api_key="unit", mode=Mode.JSON_SCHEMA, async_client=asynchronous, temperature=0.2
        )
        sdk, opts = captured(capture)
        assert type(sdk) is _load_mistral_client_type() is (Current if modern else Legacy)
        assert sdk.api_key == "unit"
        assert opts == {"use_async": asynchronous, "model": name, "temperature": 0.2, "mode": Mode.JSON_SCHEMA}


@pytest.mark.parametrize("explicit", [False, True])
def test_bedrock_credentials_and_region(capture, monkeypatch, explicit):
    constructor = Mock()
    monkeypatch.setattr("boto3.client", constructor)
    monkeypatch.setattr("instructor.v2.providers.bedrock.client.from_bedrock", capture)
    keys = ("aws_access_key_id", "aws_secret_access_key", "aws_session_token")
    for key in keys:
        monkeypatch.setenv(key.upper(), "default")
    region = "ap-south-1" if explicit else "us-east-1"
    mode = Mode.TOOLS if explicit else Mode.MD_JSON
    credentials = dict.fromkeys(keys, "override" if explicit else "default")
    options: dict[str, Any] = dict(credentials, region=region, mode=mode) if explicit else {}
    auto_client.from_provider("bedrock/amazon.titan", async_client=True, max_tokens=19, **options)
    constructor.assert_called_once_with("bedrock-runtime", region_name=region, **credentials)
    capture.assert_called_once_with(
        constructor.return_value, model="amazon.titan", mode=mode, max_tokens=19, async_client=True
    )


async def test_xai_channel_and_options(capture, monkeypatch, asynchronous):
    import grpc
    from xai_sdk.aio.client import Client as AsyncClient
    from xai_sdk.sync.client import Client

    transport = grpc.aio if asynchronous else grpc
    create_channel = transport.secure_channel
    channels = []

    def track(*args, **kwargs):
        channel = create_channel(*args, **kwargs)
        channels.append(channel)
        return channel

    monkeypatch.setattr(transport, "secure_channel", track)
    monkeypatch.setattr("instructor.v2.providers.xai.client.from_xai", capture)
    try:
        auto_client.from_provider("xai/grok", async_client=asynchronous, mode=Mode.JSON, api_key="unit", max_tokens=53)
        client, options = captured(capture)
        assert isinstance(client, AsyncClient if asynchronous else Client)
        assert options == {"model": "grok", "mode": Mode.JSON, "max_tokens": 53}
        assert len(channels) == 1
    finally:
        for channel in channels:
            await resolve(channel.close(), asynchronous)


def test_litellm_chooses_the_correct_function(capture, monkeypatch, asynchronous):
    import litellm

    monkeypatch.setattr("instructor.v2.providers.litellm.client.from_litellm", capture)
    auto_client.from_provider("litellm/local", mode=Mode.JSON, async_client=asynchronous, max_tokens=59)
    create = litellm.acompletion if asynchronous else litellm.completion
    capture.assert_called_once_with(create, model="local", mode=Mode.JSON, max_tokens=59)


@pytest.mark.parametrize("variable", ["DATABRICKS_HOST", "DATABRICKS_WORKSPACE_URL", "DATABRICKS_BASE_URL", "base_url"])
def test_databricks_config(monkeypatch, connect, variable):
    name = "databricks/local"
    with pytest.raises(ConfigurationError, match="DATABRICKS_TOKEN"):
        auto_client.from_provider(name)
    monkeypatch.setenv("DATABRICKS_TOKEN", "test-value")
    with pytest.raises(ConfigurationError, match="DATABRICKS_HOST"):
        auto_client.from_provider(name)
    url = "https://workspace.invalid"
    explicit = variable == "base_url"
    monkeypatch.setenv("DATABRICKS_HOST" if explicit else variable, "https://ignored.invalid" if explicit else url)
    settings = {"base_url": url + "/serving-endpoints/"} if explicit else {}
    sdk, wrapped = connect("databricks", timeout=10, max_retries=4, custom="value", **settings)
    assert str(sdk.base_url) == url + "/serving-endpoints/"
    assert (sdk.api_key, sdk.timeout, sdk.max_retries) == ("test-value", 10, 4)
    assert wrapped.mode is Mode.TOOLS and wrapped.kwargs["custom"] == "value" and wrapped.default_model == "local"
    assert not {"max_retries", "timeout"}.intersection(wrapped.kwargs)


@pytest.mark.parametrize("provider", ["anthropic", "deepseek", "azure"])
async def test_transport_and_validation_retries_are_independent(connect, provider, asynchronous):
    extra = {"azure_endpoint": "https://azure.invalid"} if provider == "azure" else {}
    sdk, client = connect(provider, api_key="test", max_retries=4, **extra)
    assert sdk.max_retries == 4 and "max_retries" not in client.kwargs
    client.create_fn = AsyncMock() if asynchronous else Mock()
    await resolve(client.create(str, [], max_retries=1), asynchronous)
    assert client.create_fn.call_args.kwargs["max_retries"] == 1


@given(st.integers(0, 10**9), st.integers(0, 12), st.booleans())
def test_databricks_workspace_normalization_is_idempotent(workspace, trailing, scoped):
    """04ff85e2. The serving endpoint appears once and the workspace path survives."""
    root = f"https://db{workspace}.invalid/tenant"
    expected = root + "/serving-endpoints"
    url = (expected if scoped else root) + "/" * trailing
    assert auto_client._workspace_url(url) == auto_client._workspace_url(expected) == expected
