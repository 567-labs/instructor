from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from os import environ
from typing import Any, Union

import instructor as api
from instructor import __version__
from instructor._deprecations import warn_deprecated
from instructor._factory import from_provider as from_provider
from instructor._types import Payload
from instructor.models import KnownModelName as KnownModelName
from instructor.v2.core.errors import ConfigurationError, log_provider_initialization_error
from instructor.v2.core.openai_endpoints import OPENAI_ENDPOINTS
from instructor.v2.core.provider_specs import ALIAS_TO_PROVIDER, PROVIDER_SPECS, ProviderSpec
from instructor.v2.core.providers import Mode, Provider

InstructorType = Union["api.Instructor", "api.AsyncInstructor"]

logger = logging.getLogger("instructor.auto_client")
supported_providers = list(ALIAS_TO_PROVIDER)


@dataclass(slots=True, repr=False)
class _Connection:
    spec: ProviderSpec
    async_client: bool
    api_key: str | None
    kwargs: Payload


def _missing_sdk(name: str, sdk: str, exc: Exception) -> str | None:
    """Recognize the SDK's own modules without masking missing transport dependencies."""
    if not isinstance(exc, ImportError) or not (missing := exc.name):
        return None
    spec = PROVIDER_SPECS[ALIAS_TO_PROVIDER[name]]
    if name == "bedrock" and missing.partition(".")[0] == "boto3":
        sdk = "boto3"
    if not (missing == sdk or sdk.startswith(missing + ".") or missing.startswith(sdk + ".")):
        return None
    label = _LABELS.get(name, name.capitalize())
    return f"Cannot initialize the {label} provider. {spec.sdk_hint(sdk)}"


ProviderBuilder = Callable[..., InstructorType]


def _factory(spec: ProviderSpec) -> ProviderBuilder:
    # Wrappers can share a transport while keeping their own provider identity.
    binding = spec if spec.from_function else PROVIDER_SPECS[spec.canonical_provider]
    assert binding.client_module and binding.from_function
    factory = getattr(import_module(binding.client_module), binding.from_function)
    if factory is None:
        name = spec.provider.value
        raise ConfigurationError(f"Failed to import {_LABELS.get(name, name.capitalize())} provider.")
    return factory


def _create_client(
    prefix: str, model: str, async_client: bool, mode: Mode | None, key: str | None, kwargs: Payload
) -> InstructorType:
    info = {"provider": prefix, "operation": "initialize"}
    logger.info("Initializing %s provider with model %s", prefix, model, extra=info)
    if (provider := ALIAS_TO_PROVIDER.get(prefix)) is None:
        logger.error("Error initializing %s client: unsupported provider", prefix, extra={**info, "status": "error"})
        raise ConfigurationError(f"Unsupported provider: {prefix}. Supported providers are: {supported_providers}")

    from .core.registry import require_mode

    spec = PROVIDER_SPECS[provider]
    mode = require_mode(provider, mode or spec.default_mode(model))
    module = spec.sdk_module or prefix
    build = _CONSTRUCTORS.get(module, _native)
    try:
        wrap = _factory(spec)
        sdk = build(_Connection(spec, async_client, key, kwargs))
        client = wrap(sdk, model=model, mode=mode, **kwargs)
    except Exception as exc:
        if message := _missing_sdk(prefix, module, exc):
            raise ConfigurationError(message) from exc
        log_provider_initialization_error(logger, prefix, exc, info)
        raise
    logger.info("Client initialized", extra={**info, "status": "success"})
    return client


def _take(kwargs: Payload, *keys: str) -> Payload:
    """Separate SDK constructor options from completion defaults."""
    return {key: kwargs.pop(key) for key in keys if key in kwargs}


def _env(*keys: str) -> str | None:
    return next((value for key in keys if (value := environ.get(key))), None)


def _key(given: str | None, *variables: str, error: type[Exception] = ConfigurationError) -> str:
    key = given or _env(*variables)
    if not key:
        raise error(f"{variables[0]} is not set. Set {variables[0]} or pass api_key.")
    return key


_OPENAI_KEYS = ("organization", "project", "admin_api_key", "workload_identity", "webhook_secret", "websocket_base_url")


def _http(kwargs: Payload, *keys: str) -> Payload:
    """Factory retries belong to the HTTP client. Request retries belong to validation."""
    options = _take(
        kwargs, "timeout", "default_headers", "default_query", "http_client", "_strict_response_validation", *keys
    )
    if (retries := kwargs.pop("max_retries", None)) is not None:
        options["max_retries"] = int(retries)
    return options


def _isolate_gateway(client: Any, sdk: Payload) -> None:
    """Keep ambient OpenAI credentials and headers off a newly constructed third-party client."""
    for key in ("organization", "project", "admin_api_key", "webhook_secret"):
        if sdk.get(key) is None and getattr(client, key, None) is not None:
            setattr(client, key, None)
    if environ.get("OPENAI_CUSTOM_HEADERS"):
        client._custom_headers = dict(sdk.get("default_headers") or {})


def _azure_key(key: str | None, sdk: Payload) -> str | None:
    token_provider = sdk.get("azure_ad_token_provider")
    credentials = (key, sdk.get("azure_ad_token"), token_provider)
    if sum(value is not None for value in credentials) > 1:
        raise ConfigurationError("Pass only one of api_key, azure_ad_token and azure_ad_token_provider.")
    ambient_token, ambient_key = environ.get("AZURE_OPENAI_AD_TOKEN"), environ.get("AZURE_OPENAI_API_KEY")
    if not any((*credentials, ambient_token, ambient_key)):
        raise ConfigurationError("AZURE_OPENAI_API_KEY is not set. Supply a key or an Azure AD token.")
    if token_provider and ambient_key:
        # Older SDKs otherwise send the ambient key alongside the token provider's bearer token.
        from openai.lib.azure import API_KEY_SENTINEL

        return API_KEY_SENTINEL
    return key


def _azure_openai(config: _Connection) -> Any:
    from openai import AsyncAzureOpenAI, AzureOpenAI

    kwargs = config.kwargs
    sdk = _http(kwargs, *_OPENAI_KEYS, "azure_deployment", "azure_ad_token", "azure_ad_token_provider")
    key = _azure_key(config.api_key, sdk)
    endpoint = kwargs.pop("azure_endpoint", environ.get("AZURE_OPENAI_ENDPOINT"))
    if not endpoint:
        raise ConfigurationError("AZURE_OPENAI_ENDPOINT is not set. Pass azure_endpoint.")
    cls = AsyncAzureOpenAI if config.async_client else AzureOpenAI
    version = kwargs.pop("api_version", None) or environ.get("OPENAI_API_VERSION") or "2024-10-21"
    client = cls(api_key=key, azure_endpoint=endpoint, api_version=version, **sdk)
    if key or sdk.get("azure_ad_token_provider"):
        client._azure_ad_token = None  # The SDK reads the ambient token even when given a principal.
    _isolate_gateway(client, sdk)
    return client


_CHAT_URLS = {
    **{p.value: e.base_url for p, e in OPENAI_ENDPOINTS.items()},
    "openai": None,
    "databricks": None,
    "anyscale": None,
    "together": "https://api.together.ai/v1",
    "deepseek": "https://api.deepseek.com",
    "openrouter": "https://openrouter.ai/api/v1",
    "perplexity": "https://api.perplexity.ai",
    "ollama": "http://localhost:11434/v1",
}
_CHAT_KEYS = {p.value: e.key_variables for p, e in OPENAI_ENDPOINTS.items()}
_LABELS = {
    "openrouter": "OpenRouter",
    "deepseek": "DeepSeek",
    "bedrock": "AWS Bedrock",
    "openai": "OpenAI",
    "xai": "xAI",
    "azure": "Azure OpenAI",
    "azure_openai": "Azure OpenAI",
    "anyscale": "anyscale",
    "together": "together",
    "generative-ai": "Google GenAI",
    "litellm": "LiteLLM",
    "vertexai": "VertexAI",
}


def _workspace_url(url: Any) -> str:
    if url is None:
        url = _env("DATABRICKS_BASE_URL", "DATABRICKS_HOST", "DATABRICKS_WORKSPACE_URL")
    if not url:
        raise ConfigurationError("DATABRICKS_HOST is not set. Pass base_url or set DATABRICKS_WORKSPACE_URL.")
    return str(url).rstrip("/").removesuffix("/serving-endpoints") + "/serving-endpoints"


def _openai_compatible(config: _Connection) -> Any:
    if config.spec.provider is Provider.AZURE_OPENAI:
        return _azure_openai(config)
    import openai

    provider = config.spec.provider
    name, kwargs = provider.value, config.kwargs
    key = config.api_key
    # An empty URL must never route a gateway key to the OpenAI SDK's default.
    url = kwargs.pop("base_url", None) or _CHAT_URLS[name]
    sdk = _http(kwargs, *_OPENAI_KEYS)
    cls = openai.AsyncOpenAI if config.async_client else openai.OpenAI
    match provider:
        case Provider.OPENAI:
            return cls(api_key=key, base_url=url, **sdk)
        case Provider.ANYSCALE if not url:
            raise ConfigurationError("Pass base_url for your Anyscale deployment.")
        case Provider.DATABRICKS:
            key = _key(key, "DATABRICKS_TOKEN", "DATABRICKS_API_KEY")
            url = _workspace_url(url)
            sdk.update(_take(kwargs, "app_info"))
        case Provider.OLLAMA:
            key = key or "ollama"
        case _:
            key = _key(key, *_CHAT_KEYS.get(name, (f"{name.upper()}_API_KEY",)))
    client = cls(api_key=key, base_url=url, **sdk)
    _isolate_gateway(client, sdk)
    return client


# Only these constructors use their own transport settings instead of the shared HTTP options.
_TRANSPORT_KEYS = {
    "cohere": "base_url environment client_name timeout httpx_client thread_pool_executor log_warning_experimental_features",
    "xai": "api_host channel_options metadata timeout use_insecure_channel",
}
_HTTP_KEYS = {"anthropic": ("auth_token", "credentials", "webhook_key", "profile"), "fireworks": ("account_id",)}


def _native_options(name: str, kwargs: Payload) -> Payload:
    if transport := _TRANSPORT_KEYS.get(name):
        return _take(kwargs, *transport.split())
    options = _http(kwargs, "base_url", *_HTTP_KEYS.get(name, ()))
    if name == "cerebras":
        options["warm_tcp_connection"] = kwargs.pop("warm_tcp_connection", False)
    elif name == "anthropic":
        headers = options.get("default_headers") or {}
        options["default_headers"] = {"User-Agent": f"instructor/{__version__}", **headers}
    return options


def _native(config: _Connection) -> Any:
    name = config.spec.provider.value
    module = config.spec.sdk_module
    assert module
    symbol = "ClientV2" if name == "cohere" else name.capitalize()
    if name == "xai":
        module += ".aio.client" if config.async_client else ".sync.client"
        symbol = "Client"
    elif config.async_client:
        symbol = "Async" + symbol
    sdk = __import__(module, fromlist=[symbol])
    client_type = getattr(sdk, symbol, None)
    if client_type is None:
        raise ConfigurationError(f"Upgrade the {name} SDK. {module} does not expose {symbol}.")
    options = _native_options(name, config.kwargs)
    return client_type(api_key=config.api_key, **options)


def _google(config: _Connection) -> Any:
    name, kwargs = config.spec.provider.value, config.kwargs
    if name == "generative-ai":
        warn_deprecated("The 'generative-ai' provider is deprecated. Use 'google' instead.")
    import google.genai as genai

    flags = {v for key in ("enterprise", "vertexai") if (v := kwargs.pop(key, None)) is not None}
    if len(flags) > 1:
        raise ConfigurationError("Conflicting enterprise and vertexai options.")
    vertex = next(iter(flags), name == "vertexai")
    sdk = _take(kwargs, "debug_config", "http_options", "credentials", "project", "location")
    match name:
        case "vertexai" if not vertex:
            raise ConfigurationError("The vertexai/ prefix requires the Vertex AI backend.")
        case "vertexai" if not sdk.setdefault("project", environ.get("GOOGLE_CLOUD_PROJECT")):
            raise ValueError("Project ID is required for Vertex AI. Set GOOGLE_CLOUD_PROJECT or pass project.")
        case "vertexai":
            sdk.setdefault("location", environ.get("GOOGLE_CLOUD_LOCATION", "us-central1"))
    # Project-based Vertex requests use ADC. Never supply an ambient Developer API key.
    key = config.api_key or (None if vertex else environ.get("GOOGLE_API_KEY"))
    kwargs["use_async"] = config.async_client
    return genai.Client(vertexai=vertex, api_key=key, **sdk)


def _mistral(config: _Connection) -> Any:
    from instructor.v2.providers._mistral_sdk import load_mistral_client_type

    cls = load_mistral_client_type()
    if cls is None:
        raise ImportError("Mistral client class is unavailable", name="mistralai")
    key = _key(config.api_key, "MISTRAL_API_KEY", error=ValueError)
    config.kwargs["use_async"] = config.async_client
    return cls(api_key=key)


def _bedrock(config: _Connection) -> Any:
    from instructor.v2.providers.bedrock.client import _runtime_client

    kwargs = config.kwargs
    keys = ("aws_access_key_id", "aws_secret_access_key", "aws_session_token")
    sdk = {key: value for key in keys if (value := environ.get(key.upper())) is not None}
    sdk.update(_take(kwargs, *keys))
    sdk["region_name"] = kwargs.pop("region", environ.get("AWS_DEFAULT_REGION", "us-east-1"))
    kwargs["async_client"] = config.async_client
    return _runtime_client(config.api_key, sdk)


def _litellm(config: _Connection) -> Any:
    from litellm import acompletion, completion

    create = acompletion if config.async_client else completion
    return partial(create, api_key=config.api_key) if config.api_key else create


# Prefixes and SDK names live in ProviderSpec. Only SDKs with special setup need an entry.
_CONSTRUCTORS = {
    "openai": _openai_compatible,
    "google.genai": _google,
    "mistralai": _mistral,
    "botocore": _bedrock,
    "litellm": _litellm,
}
