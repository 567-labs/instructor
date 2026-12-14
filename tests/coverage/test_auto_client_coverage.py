from __future__ import annotations

import builtins
import importlib
import logging
import os
import sys
from collections.abc import Iterator
from contextlib import AbstractContextManager, aclosing, nullcontext
from functools import partial
from importlib.metadata import metadata
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock, call, patch

import pytest
from hypothesis import given, settings, strategies as st

from instructor import AsyncInstructor, Instructor, Mode, Provider, v2
from instructor.cache import AutoCache
from instructor.v2 import auto_client
from instructor.v2.core.errors import ClientError, ConfigurationError, ModeError
from instructor.v2.core.provider_specs import ALIAS_TO_PROVIDER, PROVIDER_SPECS
from tests._models import turn
from tests.coverage._streams import mock_call, resolve
from tests.coverage.client_cleanup import close_idle_event_loop, close_provider_client
from tests.v2._modes import mode_warning

PREFIXES = {name: PROVIDER_SPECS[p] for name, p in ALIAS_TO_PROVIDER.items()}


def sdk_symbol(name: str, asynchronous: bool) -> str:
    return f"Async{name}" if asynchronous else name


def expected_provider_deprecation(provider: str) -> AbstractContextManager[Any]:
    if provider == "generative-ai":
        return pytest.warns(DeprecationWarning, match=rf"The '{provider}' provider is deprecated\.")
    return nullcontext()


@pytest.fixture(autouse=True)
def isolated_provider_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    keys = [k for k in os.environ if k.endswith("_API_KEY") or k.startswith(("AZURE_OPENAI_", "DATABRICKS_"))]
    for key in keys:
        monkeypatch.delenv(key)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "unit")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "unit")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    yield

    close_idle_event_loop()


@pytest.fixture
def connect(request, asynchronous):
    expected = AsyncInstructor if asynchronous else Instructor

    def create(provider: str, model: str = "local", **options: Any):
        wrapped = auto_client.from_provider(f"{provider}/{model}", async_client=asynchronous, **options)
        sdk = wrapped.client
        request.addfinalizer(partial(close_provider_client, sdk, async_client=asynchronous))
        assert type(wrapped) is expected
        assert wrapped.provider is PREFIXES[provider].client_provider
        assert sdk is not None
        assert callable(wrapped.create_fn)
        assert wrapped.default_model == model
        assert not {"default_headers", "base_url", "api_key", "credentials"}.intersection(wrapped.kwargs)
        return sdk, wrapped

    return create


@given(
    provider=st.sampled_from(auto_client.supported_providers),
    model=st.text(alphabet="awsX3:./é", min_size=1),
    asynchronous=st.booleans(),
)
def test_provider_dispatch_splits_only_once(provider: str, model: str, asynchronous: bool) -> None:
    """da354242, ddc099e9, b2237221, ee3fa1cf. Slashes inside model names are significant."""
    spec = PREFIXES[provider]
    build, wrap, cache = Mock(), Mock(), AutoCache()
    with (
        patch.dict(auto_client._CONSTRUCTORS, {spec.sdk_module or provider: build}),
        patch.object(auto_client, "_factory", return_value=wrap),
    ):
        result = auto_client.from_provider(f"{provider}/{model}", asynchronous, cache, api_key="secret", timeout=30)
        assert result is wrap.return_value
        config = build.call_args.args[0]
        assert config.spec is spec
        assert config.async_client is asynchronous
        assert config.api_key == "secret"
        wrap.assert_called_once_with(
            build.return_value, model=model, mode=spec.default_mode(model), timeout=30, cache=cache
        )
        for malformed in (provider, provider + "/", "/" + model):
            with pytest.raises(ConfigurationError, match="Model string must be in format"):
                auto_client.from_provider(malformed)
        for unknown in (provider.upper(), "mystery"):
            with pytest.raises(ConfigurationError, match=f"Unsupported provider: {unknown}"):
                auto_client.from_provider(f"{unknown}/{model}")
        assert build.call_count == 1


NATIVE = {
    "openai": (Mode.GEMINI_TOOLS, {Mode.RESPONSES_TOOLS_WITH_INBUILT_TOOLS: Mode.RESPONSES_TOOLS}),
    "anthropic": (Mode.TOOLS_STRICT, {}),
    "cohere": (Mode.JSON, {Mode.COHERE_TOOLS: Mode.TOOLS}),
    "google": (Mode.JSON_SCHEMA, {Mode.GENAI_JSON: Mode.JSON}),
    "mistral": (Mode.ANTHROPIC_JSON, {Mode.MISTRAL_TOOLS: Mode.TOOLS}),
    "xai": (Mode.ANTHROPIC_JSON, {Mode.XAI_TOOLS: Mode.TOOLS, Mode.XAI_JSON: Mode.MD_JSON}),
    **dict.fromkeys(("bedrock", "groq", "writer", "cerebras", "fireworks"), (Mode.RESPONSES_TOOLS, {})),
}


@pytest.mark.parametrize("provider", NATIVE)
@given(invalid=st.one_of(st.just(object()), st.none(), st.integers(), st.text(), st.lists(st.integers())))
def test_factory_names_the_rejected_client_type(provider, invalid):
    """1fffc127, 712f3bb9. Unsupported clients get a diagnostic."""
    factory = PREFIXES[provider].from_function
    assert factory
    expected = {
        "openai": "OpenAI, AsyncOpenAI",
        "anthropic": "Anthropic.*AsyncAnthropicVertex",
        "bedrock": "BaseClient",
    }
    message = f"Client must be an instance.*{expected.get(provider, '')}.*Got: {type(invalid).__name__}"
    with pytest.raises(ClientError, match=message):
        getattr(v2, factory)(invalid)


@pytest.mark.parametrize("provider", NATIVE)
async def test_native_clients_and_registered_modes(connect, provider, asynchronous, monkeypatch, own_sdk):
    invalid, aliases = NATIVE[provider]
    spec = PREFIXES[provider]
    assert spec.from_function
    assert spec.sdk_module
    factory = getattr(v2, spec.from_function)
    expected = Mode.TOOLS
    match provider:
        case "bedrock":
            sdk, wrapped = connect(provider)
            expected = Mode.MD_JSON
        case "cohere":
            sdk, wrapped = connect(provider, api_key="test", client_name="test", log_warning_experimental_features=True)
            assert {"client_name", "log_warning_experimental_features"}.isdisjoint(wrapped.kwargs)
        case "xai":
            # xAI 1.0 exposes no close method. Own the channel directly.
            import grpc
            import xai_sdk

            transport, client = (grpc.aio, xai_sdk.AsyncClient) if asynchronous else (grpc, xai_sdk.Client)
            channel = await own_sdk(transport.secure_channel("localhost:9", grpc.local_channel_credentials()))
            create = Mock(return_value=channel)
            wrap = Mock(wraps=factory)
            monkeypatch.setattr(transport, "secure_channel", create)
            monkeypatch.setattr("instructor.v2.providers.xai.client.from_xai", wrap)
            sdk, wrapped = connect(provider, api_key="test", mode=Mode.JSON_SCHEMA, max_tokens=53)
            create.assert_called_once()
            wrap.assert_called_once_with(sdk, model="local", mode=Mode.JSON_SCHEMA, max_tokens=53)
            assert isinstance(sdk, client)
            expected = Mode.JSON_SCHEMA
        case _:
            sdk, wrapped = connect(provider, api_key="test")
    assert wrapped.mode is expected
    assert type(sdk).__module__.startswith(spec.sdk_module)
    name = spec.provider.value
    with pytest.raises(ModeError, match=f"Invalid mode '{invalid.value}' for provider '{name}'") as error:
        factory(sdk, mode=invalid)
    assert (error.value.provider, error.value.mode) == (name, invalid.value)
    assert Mode.TOOLS in spec.supported_modes
    assert aliases.items() <= spec.legacy_modes.items()
    supported = {m.value for m in spec.supported_modes}
    assert supported <= set(error.value.valid_modes)
    assert all(m in str(error.value) for m in supported)
    cls = Instructor if provider in ("google", "mistral", "bedrock") else type(wrapped)
    for alias, replacement in spec.legacy_modes.items():
        with mode_warning(alias):
            direct = factory(sdk, mode=alias)
        assert direct.client is sdk
        assert (type(direct), direct.provider, direct.mode) == (cls, spec.client_provider, replacement)


@pytest.mark.parametrize("provider", ["groq", "writer", "mistral", "cerebras", "fireworks"])
def test_native_mode_override(connect, provider, asynchronous):
    mode = Mode.MD_JSON if provider == "groq" else Mode.JSON_SCHEMA
    sdk, wrapped = connect(provider, mode=mode, max_tokens=17, api_key="test")
    assert (wrapped.mode, wrapped.kwargs["max_tokens"]) == (mode, 17)
    if provider != "mistral":  # Mistral exposes both protocols on the same client.
        symbol = sdk_symbol(provider.capitalize(), asynchronous)
        module = PREFIXES[provider].sdk_module
        assert module
        assert isinstance(sdk, getattr(importlib.import_module(module), symbol))
        assert sdk.api_key == "test"


@pytest.mark.parametrize(
    "prefix,wrong",
    [(p, Mode.COHERE_TOOLS if p == "anthropic" else Mode.ANTHROPIC_TOOLS) for p in ALIAS_TO_PROVIDER]
    + [("perplexity", Mode.TOOLS), ("litellm", Mode.RESPONSES_TOOLS)],
)
def test_unsupported_mode_fails_before_client_construction(prefix, wrong, monkeypatch):
    """A provider-specific mode must never change which provider receives the request."""
    spec = PREFIXES[prefix]
    factories = [partial(auto_client.from_provider, f"{prefix}/other/Model")]
    if prefix == "litellm":
        factories.append(partial(v2.from_litellm, Mock()))
    monkeypatch.setitem(sys.modules, spec.sdk_module or prefix, None)
    for create in factories:
        with pytest.raises(ModeError) as error:
            create(mode=wrong)
        assert (error.value.provider, error.value.mode) == (spec.provider.value, wrong.value)
        assert error.value.valid_modes
        assert wrong.value not in error.value.valid_modes


@pytest.mark.parametrize("provider", ["anthropic", "deepseek", "azure"])
async def test_transport_and_validation_retries_are_independent(connect, provider, asynchronous):
    extra = {"azure_endpoint": "https://azure.invalid"} if provider == "azure" else {}
    sdk, client = connect(provider, api_key="test", max_retries=4, **extra)
    assert sdk.max_retries == 4
    assert "max_retries" not in client.kwargs
    client.create_fn = mock_call(asynchronous)
    await resolve(client.create(str, [], max_retries=1), asynchronous)
    assert client.create_fn.call_args.kwargs["max_retries"] == 1


def test_openai_settings_and_invalid_retries(connect, caplog):
    transport: dict[str, Any] = {"timeout": 12, "default_headers": {"X-Test": "yes"}, "default_query": {"trace": "on"}}
    transport.update(base_url="https://example.invalid/v1", organization="org-test", max_retries="4")
    sdk, wrapped = connect("openai", api_key="key", _strict_response_validation=True, mode=Mode.JSON, **transport)
    assert (wrapped.mode, str(sdk.base_url)) == (Mode.JSON, "https://example.invalid/v1/")
    assert (sdk.organization, sdk.max_retries, sdk.timeout) == ("org-test", 4, 12)
    assert (sdk.default_headers["X-Test"], sdk.default_query) == ("yes", {"trace": "on"})
    with pytest.raises(ValueError, match="invalid literal"):
        connect("openai", api_key="key", max_retries="invalid")
    assert "Error initializing openai client" in caplog.text


@given(
    host=st.text(alphabet="abcdef", min_size=1, max_size=10), timeout=st.integers(0, 3600), sample=st.integers(0, 100)
)
@settings(max_examples=32)
def test_sdk_options_and_request_options_are_disjoint(host, timeout, sample, asynchronous):
    """09023376, 793055c3, 36248975. Keep constructor options private."""
    transport: dict[str, Any] = dict(api_key="private", base_url=f"https://{host}.invalid/v1", timeout=timeout)
    target = "openai." + sdk_symbol("OpenAI", asynchronous)
    with patch(target) as sdk, patch("instructor.v2.providers.openai.client.from_openai") as wrap:
        auto_client.from_provider("openai/model", async_client=asynchronous, temperature=sample / 100, **transport)
        sdk.assert_called_once_with(**transport)
        wrap.assert_called_once_with(sdk.return_value, model="model", mode=Mode.TOOLS, temperature=sample / 100)


def test_azure_requires_credentials_and_an_endpoint(monkeypatch, connect):
    for key, value in {"AZURE_OPENAI_API_KEY": "secret", "AZURE_OPENAI_ENDPOINT": "https://azure.invalid"}.items():
        with pytest.raises(ConfigurationError, match=f"{key} is not set"):
            connect("azure_openai")
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("OPENAI_API_VERSION", raising=False)
    assert connect("azure")[0]._api_version == "2024-10-21"
    monkeypatch.setenv("OPENAI_API_VERSION", "unit-env-version")
    sdk, _ = connect("azure_openai", api_version="2025-01-01")
    assert type(sdk).__module__.startswith("openai.lib.azure")
    assert (sdk.api_key, sdk._api_version) == ("secret", "2025-01-01")
    other, _ = connect("azure", api_key="override", azure_endpoint="https://explicit.invalid")
    assert (other.api_key, other._api_version) == ("override", "unit-env-version")


@pytest.mark.parametrize(
    "provider,url",
    [
        ("together", "https://api.together.ai/v1"),
        ("deepseek", "https://api.deepseek.com"),
        ("openrouter", "https://openrouter.ai/api/v1"),
        ("perplexity", "https://api.perplexity.ai"),
        ("ollama", "http://localhost:11434/v1"),
        *((p.value, spec.base_url.rstrip("/")) for p, spec in auto_client.OPENAI_ENDPOINTS.items()),
    ],
)
def test_gateway_settings(monkeypatch, connect, provider, url, asynchronous):
    import openai

    env = f"{provider.upper()}_API_KEY"
    key = "ollama"
    if provider != "ollama":
        with pytest.raises(ConfigurationError, match=env):
            connect(provider)
        key = "env"
        monkeypatch.setenv(env, key)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.invalid")
    cls = getattr(openai, sdk_symbol("OpenAI", asynchronous))
    mode = {"ollama": Mode.JSON, "sarvam": Mode.MD_JSON, "perplexity": Mode.MD_JSON}.get(provider, Mode.TOOLS)
    custom = "https://custom.invalid/v1"
    for options, credentials, endpoint, expected in (
        ({}, key, url, mode),
        ({"base_url": None}, key, url, mode),
        ({"base_url": ""}, key, url, mode),
        ({"base_url": None, "api_key": "test"}, "test", url, mode),
        ({"base_url": custom, "api_key": "explicit", "mode": Mode.MD_JSON}, "explicit", custom, Mode.MD_JSON),
    ):
        sdk, client = connect(provider, max_tokens=41, default_headers={"X-Private": "private"}, **options)
        assert isinstance(sdk, cls)
        assert (sdk.api_key, str(sdk.base_url).rstrip("/")) == (credentials, endpoint)
        assert sdk.default_headers["X-Private"] == "private"
        assert (client.mode, client.kwargs["max_tokens"]) == (expected, 41)
    if provider in ("openrouter", "perplexity"):
        options = {"openrouter": {"mode": Mode.JSON_SCHEMA}, "perplexity": {}}[provider]
        direct = getattr(v2, f"from_{provider}")(sdk, model=provider, **options)
        assert direct.client is sdk
        assert type(direct) is type(client)
        assert (direct.provider, direct.mode) == (Provider(provider), options.get("mode", mode))


def test_anyscale_requires_an_explicit_deployment_url(connect, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.invalid")
    with pytest.raises(ConfigurationError, match="ANYSCALE_API_KEY is not set"):
        connect("anyscale", base_url="https://deployment.invalid")
    monkeypatch.setenv("ANYSCALE_API_KEY", "local")
    with pytest.raises(ConfigurationError, match="base_url"):
        connect("anyscale")
    sdk, _ = connect("anyscale", base_url="https://deployment.invalid/v1")
    assert str(sdk.base_url) == "https://deployment.invalid/v1/"
    assert sdk.api_key == "local"


@pytest.mark.parametrize("variable", ["DATABRICKS_HOST", "DATABRICKS_WORKSPACE_URL", "DATABRICKS_BASE_URL", "base_url"])
def test_databricks_config(monkeypatch, connect, variable):
    name = "databricks/local"
    with pytest.raises(ConfigurationError, match="DATABRICKS_TOKEN"):
        auto_client.from_provider(name)
    monkeypatch.setenv("DATABRICKS_TOKEN", "test-value")
    with pytest.raises(ConfigurationError, match="DATABRICKS_HOST"):
        auto_client.from_provider(name)
    url = "https://workspace.invalid"
    settings = {}
    if variable == "base_url":
        monkeypatch.setenv("DATABRICKS_HOST", "https://ignored.invalid")
        settings["base_url"] = url + "/serving-endpoints/"
    else:
        monkeypatch.setenv(variable, url)
    sdk, wrapped = connect("databricks", timeout=10, max_retries=4, custom="value", **settings)
    assert wrapped.provider is Provider.DATABRICKS
    assert str(sdk.base_url) == url + "/serving-endpoints/"
    assert (sdk.api_key, sdk.timeout, sdk.max_retries) == ("test-value", 10, 4)
    assert (wrapped.mode, wrapped.kwargs["custom"]) == (Mode.TOOLS, "value")
    assert not {"max_retries", "timeout"}.intersection(wrapped.kwargs)


@given(st.integers(0, 10**9), st.integers(0, 12), st.booleans())
def test_databricks_workspace_normalization_is_idempotent(workspace, trailing, scoped):
    """04ff85e2. The serving endpoint appears once and the workspace path survives."""
    root = f"https://db{workspace}.invalid/tenant"
    expected = root + "/serving-endpoints"
    url = (expected if scoped else root) + "/" * trailing
    assert auto_client._workspace_url(url) == auto_client._workspace_url(expected) == expected


OLLAMA_MODES = {
    **dict.fromkeys(
        "llama3.1 llama3.2 llama4 mistral-nemo firefunction-v2 command-a command-r qwen2.5 qwen3 devstral".split(),
        Mode.TOOLS,
    ),
    **dict.fromkeys(("phi4-mini", "llama3x1", "qwen2-5"), Mode.JSON),
}


@pytest.mark.parametrize("family", OLLAMA_MODES)
@pytest.mark.parametrize("key,expected", [(None, "ollama"), ("sec", "sec")])
def test_ollama_keys_and_tagged_model_families(family, key, expected, connect, caplog):
    from instructor.auto_client import from_provider

    assert from_provider is auto_client.from_provider
    with caplog.at_level(logging.INFO, logger="instructor.auto_client"):
        sdk, client = connect("ollama", f"namespace/{family.upper()}:8b", api_key=key)
    assert client.mode is OLLAMA_MODES[family]
    assert (sdk.api_key, sdk.base_url.host) == (expected, "localhost")
    assert "Initializing ollama provider" in caplog.text
    assert "Client initialized" in caplog.text


async def test_anthropic_agent_and_default_token_limit(connect, asynchronous):
    import json

    from instructor import from_anthropic
    from instructor.core.exceptions import IncompleteOutputException
    from tests.coverage._anthropic import message, sdk_httpx

    def capped(request):
        assert json.loads(request.content)["max_tokens"] == 32
        return sdk_httpx.Response(200, json=message(stop_reason="max_tokens").model_dump())

    sdk, default = connect("anthropic", api_key="key", mode=Mode.TOOLS)
    direct = from_anthropic(sdk)
    assert direct.client is sdk
    assert type(direct) is type(default)
    assert direct.mode is default.mode is Mode.TOOLS
    assert direct.provider is default.provider
    assert direct.kwargs["max_tokens"] == default.kwargs["max_tokens"] == 4096
    assert sdk.default_headers["User-Agent"].startswith("instructor/")
    custom = {"X-Private": "test-only"}
    url = "https://example.invalid/v1"
    http = sdk_httpx.AsyncClient if asynchronous else sdk_httpx.Client
    transport = dict(default_headers=custom, base_url=url, http_client=http(transport=sdk_httpx.MockTransport(capped)))
    sdk, limited = connect("anthropic", api_key="key", max_tokens=32, mode=Mode.JSON, **transport)
    assert custom.items() <= sdk.default_headers.items()
    assert sdk.default_headers["User-Agent"].startswith("instructor/")
    assert (str(sdk.base_url).rstrip("/"), limited.mode) == (url, Mode.JSON)
    with pytest.raises(IncompleteOutputException):
        await resolve(limited.create(str, turn("Summarize Paris")), asynchronous)


def test_vertex_prefix_requires_vertex_and_a_project(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with pytest.raises(ValueError, match="Project ID is required"):
        auto_client.from_provider("vertexai/test")
    with pytest.raises(ConfigurationError, match="Vertex AI backend"):
        auto_client.from_provider("vertexai/test", vertexai=False)
    with pytest.raises(ConfigurationError, match="Conflicting"):
        auto_client.from_provider("google/test", enterprise=True, vertexai=False)


@pytest.mark.parametrize("provider", ["google", "generative-ai", "gemini", "vertexai"])
def test_google_credentials_defaults_and_model_override(monkeypatch, connect, provider):
    """Vertex project credentials must win over a Developer API key in the same process."""
    from google import genai
    from google.auth.credentials import AnonymousCredentials

    monkeypatch.setenv("GOOGLE_API_KEY", "developer-key")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "europe-west1")
    vertex = provider == "vertexai"
    kwargs: dict[str, Any] = {"credentials": AnonymousCredentials()} if vertex else {}
    with expected_provider_deprecation(provider):
        sdk, client = connect(provider, "model", max_tokens=23, **kwargs)
    assert isinstance(sdk, genai.Client)
    assert sdk.vertexai == vertex
    assert sdk._api_client.api_key == (None if vertex else "developer-key")
    if vertex:
        assert (sdk._api_client.project, sdk._api_client.location) == ("project", "europe-west1")
    assert client.kwargs["max_tokens"] == 23
    assert client.mode is (Mode.JSON if provider == "gemini" else Mode.TOOLS)
    monkeypatch.setattr(genai, "Client", Mock(side_effect=ImportError("socksio")))
    with expected_provider_deprecation(provider), pytest.raises(ImportError, match="^socksio$"):
        auto_client.from_provider(f"{provider}/model")


@given(model=st.text(alphabet="aB3.:/-", min_size=1), asynchronous=st.booleans())
def test_google_builder_preserves_explicit_model(model, asynchronous):
    with patch("google.genai.Client") as sdk, patch("instructor.v2.providers.genai.client.from_genai") as wrap:
        auto_client.from_provider(f"google/{model}", async_client=asynchronous, api_key="local")
    wrap.assert_called_once_with(sdk.return_value, model=model, mode=Mode.TOOLS, use_async=asynchronous)


@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize("backend", ["google", "vertexai", "enterprise", "gemini"])
async def test_google_wire_is_scoped_and_preserves_caller_options(monkeypatch, backend, asynchronous):
    from google.auth.credentials import AnonymousCredentials
    from google.genai import types
    from httpx import AsyncHTTPTransport
    from pydantic import BaseModel, Field, field_validator

    from tests._http_server import QuietHandler, serve

    class Answer(BaseModel):
        value: int = Field(ge=1, le=9)

        @field_validator("value")
        @classmethod
        def verify(cls, value, info):
            info.context["validated"].append(value)
            return value

    seen = []
    context: dict[str, list[int]] = {"validated": []}

    call = {"name": "Answer", "args": {"value": 7}, "id": "test-call"}
    part = {"text": '{"value":7}'} if backend == "gemini" else {"functionCall": call}

    class Service(QuietHandler):
        def do_POST(self):
            seen.append((self.path, self.headers, self.read_json()))
            content = {"role": "model", "parts": [part]}
            self.send_json({"candidates": [{"content": content, "finishReason": "STOP"}]})

    monkeypatch.setenv("GOOGLE_API_KEY", "developer-key")
    credentials = AnonymousCredentials()
    credentials.token = "local-token"
    vertex = backend in ("vertexai", "enterprise")
    project = dict(credentials=credentials, project="demo", location="global")
    prefix, kwargs = {"vertexai": ("vertexai", project), "enterprise": ("google", dict(project, enterprise=True))}.get(
        backend, (backend, {})
    )
    config = types.GenerateContentConfig.model_validate({"tool_config": {"function_calling_config": {"mode": "AUTO"}}})
    previous = types.Part(text="before")
    turns = [{"role": "assistant", "content": [previous]}, {"role": "user", "content": [{"type": "text", "text": "7"}]}]
    with serve(Service) as url:
        # Exercise the transport used by a standalone [google-genai] install.
        http = {"base_url": url, "async_client_args": {"transport": AsyncHTTPTransport()}}
        client = auto_client.from_provider(f"{prefix}/model", async_client=asynchronous, http_options=http, **kwargs)
        with client.client as sdk:
            async with aclosing(sdk.aio):
                result = await resolve(client.create(Answer, turns, config=config, context=context), asynchronous)
    assert result.value == 7
    assert config.tools is None
    assert turns[0]["content"][0] is previous
    [(path, headers, body)] = seen
    assert path.endswith("/models/model:generateContent")
    assert ("/projects/demo/locations/global/" in path) == vertex
    auth = (None, "Bearer local-token") if vertex else ("developer-key", None)
    assert (headers.get("x-goog-api-key"), headers.get("authorization")) == auth
    assert context["validated"] == [7]
    schema = (
        body["generationConfig"]["responseSchema"]
        if backend == "gemini"
        else body["tools"][0]["functionDeclarations"][0]["parameters"]
    )
    value = schema["properties"]["value"]
    assert (value["minimum"], value["maximum"]) == (1, 9)
    assert "safetySettings" not in body
    assert body["toolConfig"]["functionCallingConfig"]["mode"] == "AUTO"
    assert body["contents"] == [
        {"role": "model", "parts": [{"text": "before"}]},
        {"role": "user", "parts": [{"text": "7"}]},
    ]


def test_mistral_requires_explicit_or_environment_key(connect, monkeypatch):
    with pytest.raises(ValueError, match="MISTRAL_API_KEY is not set"):
        connect("mistral")
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    connect("mistral")


class MistralV2(SimpleNamespace):
    pass


@pytest.mark.parametrize(
    "modern,imports", [(MistralV2, [call("mistralai.client")]), (None, [call("mistralai.client"), call("mistralai")])]
)
@given(asynchronous=st.booleans(), name=st.text(min_size=1, max_size=24))
@settings(max_examples=20)
def test_both_mistral_layouts_preserve_model_and_options(modern, imports, asynchronous, name):
    """36301bbb, 29119abb, a2b108a0. Chat and Batch prefer the same SDK v2 class over the v1 root."""
    from instructor.batch.providers.mistral import _load_mistral_client_type

    capture = Mock()
    with pytest.MonkeyPatch.context() as ctx:
        ctx.setattr("instructor.v2.providers.mistral.client.from_mistral", capture)
        ctx.setitem(sys.modules, "mistralai.client", SimpleNamespace(Mistral=modern))
        ctx.setitem(sys.modules, "mistralai", SimpleNamespace(Mistral=SimpleNamespace))
        auto_client.from_provider(
            f"mistral/{name}", api_key="unit", mode=Mode.JSON_SCHEMA, async_client=asynchronous, temperature=0.2
        )
        (sdk,) = capture.call_args.args
        load = Mock(wraps=importlib.import_module)
        ctx.setattr(importlib, "import_module", load)
        assert type(sdk) is _load_mistral_client_type() is (modern or SimpleNamespace)
        assert load.call_args_list == imports
        assert sdk.api_key == "unit"
        capture.assert_called_once_with(sdk, use_async=asynchronous, model=name, temperature=0.2, mode=Mode.JSON_SCHEMA)


@pytest.mark.parametrize(
    "model,override,default",
    [
        ("anthropic.claude-3-7-sonnet", None, Mode.TOOLS),
        ("amazon.titan-text", None, Mode.MD_JSON),
        ("amazon.titan", Mode.TOOLS, Mode.TOOLS),
    ],
)
def test_bedrock_credentials_and_region(monkeypatch, connect, model, override, default):
    import boto3
    from botocore.client import BaseClient

    from instructor import from_bedrock

    keys = ("aws_access_key_id", "aws_secret_access_key", "aws_session_token")
    credentials = {key: "ambient-" + key for key in keys}
    for key, value in credentials.items():
        monkeypatch.setenv(key.upper(), value)
    region, options = "us-east-1", {}
    if override:
        region = "ap-south-1"
        credentials = {key: "explicit-" + key for key in keys}
        options = dict(credentials, region=region, mode=override)
    with patch.object(boto3, "client", wraps=boto3.client) as constructor:
        sdk, client = connect("bedrock", model, max_tokens=19, **options)
    constructor.assert_called_once_with("bedrock-runtime", region_name=region, **credentials)
    assert isinstance(sdk, BaseClient)
    assert (sdk.meta.service_model.service_name, sdk.meta.region_name) == ("bedrock-runtime", region)
    assert (client.mode, client.kwargs) == (default, {"max_tokens": 19})
    signer = sdk._request_signer._credentials
    assert (signer.access_key, signer.secret_key, signer.token) == tuple(credentials.values())
    assert from_bedrock(sdk).mode is Mode.TOOLS
    assert from_bedrock(sdk, model="amazon.nova-pro-v1:0").mode is Mode.MD_JSON
    assert from_bedrock(sdk, Mode.TOOLS, model="amazon.nova-pro-v1:0").mode is Mode.TOOLS
    with pytest.raises(ModeError):
        from_bedrock(sdk, mode=Mode.PARALLEL_TOOLS)


async def test_litellm_chooses_the_correct_function(monkeypatch, asynchronous):
    import litellm

    from instructor import from_litellm
    from tests.coverage._openai import value_reply
    from tests.v2._answers import Value

    name, wrapper = ("acompletion", AsyncInstructor) if asynchronous else ("completion", Instructor)
    original = getattr(litellm, name)
    assert type(from_litellm(original)) is wrapper
    with patch("instructor.v2.providers.litellm.client.from_litellm") as wrap:
        auto_client.from_provider("litellm/local", mode=Mode.JSON, async_client=asynchronous, max_tokens=59)
        wrap.assert_called_once_with(original, model="local", mode=Mode.JSON, max_tokens=59)

    send = mock_call(asynchronous, spec_set=[], return_value=value_reply(7))
    monkeypatch.setattr(litellm, name, send)
    client = auto_client.from_provider(
        "litellm/openai/local", mode=Mode.JSON, async_client=asynchronous, api_key="secret"
    )
    assert "api_key" not in client.kwargs
    for override in ({}, {"model": "other"}):
        result = await resolve(client.create(response_model=Value, messages=[], **override), asynchronous)
        assert (result.value, send.call_args.kwargs["api_key"]) == (7, "secret")
        assert send.call_args.kwargs["model"] == override.get("model", "openai/local")


EXTRAS = {name.replace("_", "-") for name in metadata("instructor").get_all("Provides-Extra") or []}


@pytest.mark.parametrize("provider", ALIAS_TO_PROVIDER)
def test_import_failures_report_valid_installs_and_keep_private_payloads_out_of_logs(provider, monkeypatch, caplog):
    spec = PREFIXES[provider]
    module = {"bedrock": "boto3", "generative-ai": "google", "xai": "xai_sdk.sync.client"}.get(
        provider, spec.sdk_module or provider
    )
    failure: Exception = ModuleNotFoundError(name=module)

    def checked(load, name, *args, **kwargs):
        if name == module or name.startswith(module + "."):
            raise failure
        return load(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", partial(checked, builtins.__import__))
    monkeypatch.setattr(importlib, "import_module", partial(checked, importlib.import_module))
    with expected_provider_deprecation(provider), pytest.raises(ConfigurationError) as err:
        auto_client.from_provider(provider + "/model", api_key="key")
    message = str(err.value).lower()
    labels = {"azure_openai": "azure openai", "generative-ai": "google genai", "bedrock": "aws bedrock"}
    label = labels.get(spec.provider.value, provider)
    assert spec.extra in EXTRAS
    assert all(part in message for part in (f"{label} provider", "pip install", f"instructor[{spec.extra}]"))

    caplog.clear()
    failure = RuntimeError("private payload")
    with expected_provider_deprecation(provider), pytest.raises(RuntimeError) as raised:
        auto_client.from_provider(provider + "/model", api_key="key")
    assert raised.value is failure
    assert "private payload" not in caplog.text
    (record,) = [r for r in caplog.records if (r.name, r.levelno) == ("instructor.auto_client", logging.ERROR)]
    assert f"Error initializing {provider} client" in record.message
    assert (record.exc_info, record.__dict__["status"]) == (None, "error")


@pytest.mark.parametrize("provider,name", [("cohere", "ClientV2"), ("fireworks", "Fireworks")])
def test_obsolete_sdk_reports_missing_client_type(monkeypatch, provider, name, asynchronous):
    monkeypatch.setitem(sys.modules, provider, ModuleType(provider))
    symbol = sdk_symbol(name, asynchronous)
    with pytest.raises(ConfigurationError, match=rf"Upgrade the {provider} SDK.*{symbol}"):
        auto_client.from_provider(f"{provider}/model", async_client=asynchronous)


@pytest.mark.parametrize("provider,label", [("anthropic", "Anthropic"), ("xai", "xAI")])
def test_unavailable_factory(monkeypatch, provider, label):
    monkeypatch.setattr(f"instructor.v2.providers.{provider}.client.from_{provider}", None)
    with pytest.raises(ConfigurationError, match=f"Failed to import {label} provider"):
        auto_client.from_provider(f"{provider}/unit", api_key="test")


@pytest.mark.parametrize("provider", ["openai", "bedrock"])
@given(name=st.text(alphabet="xyz012.", min_size=1, max_size=16))
@settings(max_examples=32)
def test_unrelated_transport_imports_propagate(provider, asynchronous, name):
    """069699b9. A broken transport is not a missing SDK, even with a SOCKS proxy."""
    target = "boto3.client" if provider == "bedrock" else "openai." + sdk_symbol("OpenAI", asynchronous)
    for missing in (ModuleNotFoundError(name="transport." + name), ImportError("socksio")):
        with (
            patch(target, side_effect=missing),
            patch("builtins.__import__", wraps=builtins.__import__) as imports,
            pytest.raises(ImportError) as err,
        ):
            auto_client.from_provider(provider + "/model", async_client=asynchronous)
        assert err.value is missing
        assert all(call.args[0] != "httpx" for call in imports.call_args_list)
