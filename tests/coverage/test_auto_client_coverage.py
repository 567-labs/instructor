from __future__ import annotations

import builtins
import importlib
import logging
import os
import re
import sys
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, nullcontext
from functools import partial
from importlib.metadata import metadata
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from hypothesis import given, settings, strategies as st

from instructor import AsyncInstructor, Instructor, Mode, Provider
from instructor.v2 import auto_client
from instructor.v2.core.errors import ConfigurationError, ModeError
from instructor.v2.core.provider_specs import ALIAS_TO_PROVIDER, PROVIDER_SPECS
from tests.coverage._streams import resolve
from tests.coverage.client_cleanup import close_idle_event_loop, close_provider_client


def expected_provider_deprecation(provider: str) -> AbstractContextManager[Any]:
    if provider == "generative-ai":
        return pytest.warns(DeprecationWarning, match=rf"The '{provider}' provider is deprecated\.")
    return nullcontext()


@pytest.fixture(autouse=True)
def isolated_provider_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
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
    if provider == "cohere":
        opts.update(client_name="test", log_warning_experimental_features=True)
    sdk, wrapped = connect(provider, **opts)
    assert opts.keys().isdisjoint(wrapped.kwargs)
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
    monkeypatch.delenv("OPENAI_API_VERSION", raising=False)
    assert connect("azure")[0]._api_version == "2024-10-21"
    monkeypatch.setenv("OPENAI_API_VERSION", "unit-env-version")
    sdk, _ = connect("azure_openai", api_version="2025-01-01")
    assert type(sdk).__module__.startswith("openai.lib.azure")
    assert sdk.api_key == "secret" and sdk._api_version == "2025-01-01"
    other, _ = connect("azure", api_key="override", azure_endpoint="https://explicit.invalid")
    assert other.api_key == "override" and other._api_version == "unit-env-version"


async def test_anthropic_agent_and_default_token_limit(connect, asynchronous):
    import json

    from instructor import from_anthropic
    from instructor.core.exceptions import IncompleteOutputException
    from tests.coverage._anthropic import message, sdk_httpx

    def capped(request):
        assert json.loads(request.content)["max_tokens"] == 32
        return sdk_httpx.Response(200, json=message(stop_reason="max_tokens").model_dump())

    sdk, default = connect("anthropic", api_key="key")
    assert sdk.default_headers["User-Agent"].startswith("instructor/") and default.kwargs["max_tokens"] == 4096
    assert from_anthropic(sdk, model="local").kwargs["max_tokens"] == default.kwargs["max_tokens"]
    custom = {"X-Private": "test-only"}
    url = "https://example.invalid/v1"
    http = sdk_httpx.AsyncClient if asynchronous else sdk_httpx.Client
    sdk, limited = connect(
        "anthropic",
        api_key="key",
        max_tokens=32,
        mode=Mode.JSON,
        default_headers=custom,
        base_url=url,
        http_client=http(transport=sdk_httpx.MockTransport(capped)),
    )
    assert custom.items() <= sdk.default_headers.items()
    assert sdk.default_headers["User-Agent"].startswith("instructor/")
    assert str(sdk.base_url).rstrip("/") == url and limited.mode is Mode.JSON
    with pytest.raises(IncompleteOutputException):
        await resolve(limited.create(str, [{"role": "user", "content": "Summarize Paris"}]), asynchronous)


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
    label = {
        "azure": "azure openai",
        "azure_openai": "azure openai",
        "generative-ai": "google genai",
        "bedrock": "aws bedrock",
    }.get(provider, provider)
    assert f"{label} provider" in message and "pip install" in message
    extra = re.search(r"instructor\[([\w-]+)\]", message)
    assert extra and extra[1] == spec.extra and spec.extra in EXTRAS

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


def test_litellm_has_no_sdk_responses_endpoint(monkeypatch):
    from instructor import from_litellm

    monkeypatch.setitem(sys.modules, "litellm", None)
    for build in (partial(auto_client.from_provider, "litellm/openai/model"), partial(from_litellm, Mock())):
        with pytest.raises(ModeError) as err:
            build(mode=Mode.RESPONSES_TOOLS)
        assert err.value.provider == "litellm"
        assert Mode.RESPONSES_TOOLS.value not in err.value.valid_modes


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
        ("together", "https://api.together.ai/v1"),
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


@pytest.mark.parametrize("provider,module", [("cerebras", "cerebras.cloud.sdk"), ("fireworks", "fireworks")])
def test_cloud_sdk_credentials_and_defaults(provider, module, connect, asynchronous):
    sdk = importlib.import_module(module)
    client, wrapper = connect(provider, api_key="key", mode=Mode.JSON_SCHEMA, max_tokens=17)
    assert isinstance(client, getattr(sdk, ("Async" if asynchronous else "") + provider.capitalize()))
    assert client.api_key == "key"
    assert wrapper.mode is Mode.JSON_SCHEMA
    assert wrapper.default_model == "local"
    assert wrapper.kwargs["max_tokens"] == 17


@pytest.mark.parametrize("provider,label", [("anthropic", "Anthropic"), ("xai", "xAI")])
def test_unavailable_factory(monkeypatch, provider, label):
    monkeypatch.setattr(f"instructor.v2.providers.{provider}.client.from_{provider}", None)
    with pytest.raises(ConfigurationError, match=f"Failed to import {label} provider"):
        auto_client.from_provider(f"{provider}/unit", api_key="test")


def test_vertex_prefix_requires_vertex_and_a_project(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with pytest.raises(ValueError, match="Project ID is required"):
        auto_client.from_provider("vertexai/test")
    with pytest.raises(ConfigurationError, match="Vertex AI backend"):
        auto_client.from_provider("vertexai/test", vertexai=False)
    with pytest.raises(ConfigurationError, match="Conflicting"):
        auto_client.from_provider("google/test", enterprise=True, vertexai=False)


@pytest.mark.parametrize("provider", ["google", "generative-ai", "gemini", "vertexai"])
def test_google_credentials_defaults_and_model_override(monkeypatch, provider, asynchronous):
    """Vertex project credentials must win over a Developer API key in the same process."""
    from google import genai
    from google.auth.credentials import AnonymousCredentials

    monkeypatch.setenv("GOOGLE_API_KEY", "developer-key")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "europe-west1")
    vertex = provider == "vertexai"
    kwargs: dict[str, Any] = {"credentials": AnonymousCredentials()} if vertex else {}
    with expected_provider_deprecation(provider):
        client = auto_client.from_provider(f"{provider}/model", async_client=asynchronous, max_tokens=23, **kwargs)
    with client.client as sdk:
        assert isinstance(sdk, genai.Client) and sdk.vertexai == vertex
        assert sdk._api_client.api_key == (None if vertex else "developer-key")
        if vertex:
            assert sdk._api_client.project == "project" and sdk._api_client.location == "europe-west1"
        assert isinstance(client, AsyncInstructor) == asynchronous
        assert client.default_model == "model" and client.kwargs["max_tokens"] == 23
        assert client.mode is (Mode.JSON if provider == "gemini" else Mode.TOOLS)
    monkeypatch.setattr(genai, "Client", Mock(side_effect=ImportError("socksio")))
    with expected_provider_deprecation(provider), pytest.raises(ImportError, match="^socksio$"):
        auto_client.from_provider(f"{provider}/model")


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

    class Service(QuietHandler):
        def do_POST(self):
            seen.append((self.path, self.headers, self.read_json()))
            call = {"name": "Answer", "args": {"value": 7}, "id": "test-call"}
            part = {"text": '{"value":7}'} if backend == "gemini" else {"functionCall": call}
            content = {"role": "model", "parts": [part]}
            self.send_json({"candidates": [{"content": content, "finishReason": "STOP"}]})

    monkeypatch.setenv("GOOGLE_API_KEY", "developer-key")
    credentials = AnonymousCredentials()
    credentials.token = "local-token"
    vertex = backend in ("vertexai", "enterprise")
    kwargs: dict[str, Any] = {"credentials": credentials, "project": "demo", "location": "global"} if vertex else {}
    prefix = "google" if backend == "enterprise" else backend
    if backend == "enterprise":
        kwargs["enterprise"] = True
    config = types.GenerateContentConfig(
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.AUTO)
        )
    )
    previous = types.Part(text="before")
    turns = [{"role": "assistant", "content": [previous]}, {"role": "user", "content": [{"type": "text", "text": "7"}]}]
    with serve(Service) as url:
        # Exercise the transport used by a standalone [google-genai] install.
        http = {"base_url": url, "async_client_args": {"transport": AsyncHTTPTransport()}}
        client = auto_client.from_provider(f"{prefix}/model", async_client=asynchronous, http_options=http, **kwargs)
        with client.client as sdk:
            try:
                result = await resolve(
                    client.create(response_model=Answer, messages=turns, config=config, context=context), asynchronous
                )
            finally:
                await sdk.aio.aclose()
    assert result.value == 7 and config.tools is None and turns[0]["content"][0] is previous
    [(path, headers, body)] = seen
    assert path.endswith("/models/model:generateContent")
    assert ("/projects/demo/locations/global/" in path) == vertex
    assert headers.get("x-goog-api-key") == (None if vertex else "developer-key")
    assert headers.get("authorization") == ("Bearer local-token" if vertex else None)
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
        auto_client.from_provider(
            "xai/grok", async_client=asynchronous, mode=Mode.JSON_SCHEMA, api_key="unit", max_tokens=53
        )
        client, options = captured(capture)
        assert isinstance(client, AsyncClient if asynchronous else Client)
        assert options == {"model": "grok", "mode": Mode.JSON_SCHEMA, "max_tokens": 53}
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
    assert wrapped.provider is Provider.DATABRICKS
    assert str(sdk.base_url) == url + "/serving-endpoints/"
    assert (sdk.api_key, sdk.timeout, sdk.max_retries) == ("test-value", 10, 4)
    assert wrapped.mode is Mode.TOOLS and wrapped.kwargs["custom"] == "value" and wrapped.default_model == "local"
    assert not {"max_retries", "timeout"}.intersection(wrapped.kwargs)


@pytest.mark.parametrize("prefix", ALIAS_TO_PROVIDER)
def test_unsupported_mode_fails_before_client_construction(prefix, monkeypatch):
    """A provider-specific mode must never change which provider receives the request."""
    spec = PROVIDER_SPECS[ALIAS_TO_PROVIDER[prefix]]
    wrong = Mode.COHERE_TOOLS if prefix == "anthropic" else Mode.ANTHROPIC_TOOLS
    with monkeypatch.context() as ctx:
        ctx.setitem(sys.modules, spec.sdk_module or prefix, None)
        with pytest.raises(ModeError) as error:
            auto_client.from_provider(prefix + "/other/Model", mode=wrong)
    assert error.value.mode == wrong.value and error.value.valid_modes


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


def test_anyscale_requires_an_explicit_deployment_url(connect, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.invalid")
    monkeypatch.setenv("ANYSCALE_API_KEY", "local")
    with pytest.raises(ConfigurationError, match="base_url"):
        connect("anyscale")
    sdk, client = connect("anyscale", base_url="https://deployment.invalid/v1")
    assert str(sdk.base_url) == "https://deployment.invalid/v1/"
    assert sdk.api_key == "local" and client.default_model == "local"
