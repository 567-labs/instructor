from __future__ import annotations

import logging
import re
from collections.abc import Callable
from functools import partial
from os import environ
from typing import Any, Protocol, Union

from typing_extensions import NotRequired, TypedDict, Unpack

import instructor as api
from instructor import __version__
from instructor._deprecations import warn_deprecated
from instructor._factory import from_provider as from_provider
from instructor._types import Payload
from instructor.models import KnownModelName as KnownModelName
from instructor.v2.core.errors import ConfigurationError, log_provider_initialization_error
from instructor.v2.core.openai_endpoints import OPENAI_ENDPOINTS
from instructor.v2.core.provider_specs import ALIAS_TO_PROVIDER, PROVIDER_SPECS
from instructor.v2.core.providers import Mode, Provider

InstructorType = Union["api.Instructor", "api.AsyncInstructor"]

logger = logging.getLogger("instructor.auto_client")
supported_providers = list(ALIAS_TO_PROVIDER)


class _BuilderOptions(TypedDict):
    provider: str
    model_name: str
    async_client: bool
    mode: Mode | None
    api_key: str | None
    kwargs: Payload
    provider_info: dict[str, str]
    env_var: NotRequired[str | tuple[str, ...]]
    default_base_url: NotRequired[str]
    factory_name: NotRequired[str]
    default_mode: NotRequired[Mode | None]


class _Builder(Protocol):
    __name__: str

    def __call__(self, **config: Unpack[_BuilderOptions]) -> InstructorType: ...


def _missing_sdk(name: str, missing: str) -> str | None:
    """Recognize the SDK's own modules without masking missing transport dependencies."""
    sdk = PROVIDER_SPECS[ALIAS_TO_PROVIDER[name]].sdk_module or name
    if name == "bedrock" and missing.partition(".")[0] == "boto3":
        sdk = "boto3"
    if not (missing == sdk or sdk.startswith(missing + ".") or missing.startswith(sdk + ".")):
        return None
    if name == "xai":
        return 'The xAI provider needs the optional dependency `xai-sdk`. Install it with `uv pip install "instructor[xai]"`.'
    label = _LABELS.get(name, name.capitalize())
    package = {"writerai": "writer-sdk", "fireworks": "fireworks-ai"}.get(sdk, sdk.replace(".", "-"))
    extra = name if name in ("writer", "vertexai", "bedrock", "mistral") else package
    install = f"'instructor[{extra}]'"
    return f"The {package} package is required to use the {label} provider. Install it with `pip install {install}`."


_Create = Callable[[_BuilderOptions], InstructorType]
_PROVIDER_BUILDERS: dict[str, _Builder] = {}


def _builder(*providers: str) -> Callable[[_Create], _Builder]:
    """Register the shared constructor without importing the selected SDK."""

    def register(create: _Create) -> _Builder:
        def build(**config: Unpack[_BuilderOptions]) -> InstructorType:
            name, info = config["provider"], config["provider_info"]
            try:
                client = create(config)
            except Exception as exc:
                if isinstance(exc, ImportError) and exc.name and (message := _missing_sdk(name, exc.name)):
                    raise ConfigurationError(message) from exc
                log_provider_initialization_error(logger, name, exc, info)
                raise
            logger.info("Client initialized", extra={**info, "status": "success"})
            return client

        for name in providers:
            for alias in PROVIDER_SPECS[Provider(name)].aliases:
                _PROVIDER_BUILDERS[alias] = build
        return build

    return register


ProviderBuilder = Callable[..., InstructorType]


def _factory(name: str, attribute: str | None = None) -> ProviderBuilder:
    spec = PROVIDER_SPECS[ALIAS_TO_PROVIDER[name]]
    assert spec.client_module and spec.from_function
    module = __import__(spec.client_module, fromlist=[spec.from_function])
    factory = getattr(module, attribute or spec.from_function)
    if factory is None:
        raise ConfigurationError(f"Failed to import {_LABELS.get(name, name.capitalize())} provider.")
    return factory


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


def _bind(
    factory: ProviderBuilder, client: Any, config: _BuilderOptions, default: Mode | None = Mode.TOOLS
) -> InstructorType:
    options = config["kwargs"]
    if mode := config["mode"] or default:
        options = dict(options, mode=mode)
    return factory(client, model=config["model_name"], **options)


_OPENAI_KEYS = ("organization", "project", "admin_api_key", "workload_identity", "webhook_secret", "websocket_base_url")


def _http(kwargs: Payload, *keys: str) -> Payload:
    """Factory retries belong to the HTTP client. Request retries belong to validation."""
    options = _take(
        kwargs, "timeout", "default_headers", "default_query", "http_client", "_strict_response_validation", *keys
    )
    if (retries := kwargs.pop("max_retries", None)) is not None:
        options["max_retries"] = int(retries)
    return options


@_builder("azure_openai")
def _build_azure_openai(config: _BuilderOptions) -> InstructorType:
    from openai import AsyncAzureOpenAI, AzureOpenAI

    kwargs = config["kwargs"]
    key = config["api_key"]
    sdk = _http(kwargs, *_OPENAI_KEYS, "azure_deployment", "azure_ad_token", "azure_ad_token_provider")
    token_provider = sdk.get("azure_ad_token_provider")
    credentials = (key, sdk.get("azure_ad_token"), token_provider)
    if sum(value is not None for value in credentials) > 1:
        raise ConfigurationError("Pass only one of api_key, azure_ad_token and azure_ad_token_provider.")
    if not any(credentials) and not (environ.get("AZURE_OPENAI_AD_TOKEN") or environ.get("AZURE_OPENAI_API_KEY")):
        raise ConfigurationError("AZURE_OPENAI_API_KEY is not set. Supply a key or an Azure AD token.")
    endpoint = kwargs.pop("azure_endpoint", environ.get("AZURE_OPENAI_ENDPOINT"))
    if not endpoint:
        raise ConfigurationError("AZURE_OPENAI_ENDPOINT is not set. Pass azure_endpoint.")
    if token_provider and environ.get("AZURE_OPENAI_API_KEY"):
        # Older SDKs otherwise send the ambient key alongside the token provider's bearer token.
        from openai.lib.azure import API_KEY_SENTINEL

        key = API_KEY_SENTINEL
    cls = AsyncAzureOpenAI if config["async_client"] else AzureOpenAI
    version = kwargs.pop("api_version", None) or environ.get("OPENAI_API_VERSION") or "2024-10-21"
    client = cls(api_key=key, azure_endpoint=endpoint, api_version=version, **sdk)
    if (key or token_provider) and environ.get("AZURE_OPENAI_AD_TOKEN"):
        # OpenAI 2.x also reads this variable when another principal was selected.
        # Clear only the new client's ambient token. Never patch the process environment.
        client._azure_ad_token = None
    return _bind(_factory(config["provider"]), client, config)


_CHAT_URLS = {
    **{p.value: e.base_url for p, e in OPENAI_ENDPOINTS.items()},
    "openai": None,
    "databricks": None,
    "anyscale": None,
    "together": "https://api.together.xyz/v1",
    "deepseek": "https://api.deepseek.com",
    "openrouter": "https://openrouter.ai/api/v1",
    "perplexity": "https://api.perplexity.ai",
    "ollama": "http://localhost:11434/v1",
}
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
_OLLAMA_TOOLS = re.compile(r"llama(?:3\.[12]|4)|mistral-nemo|firefunction-v2|command-[ar]|qwen(?:2\.5|3)|devstral")


def _workspace_url(url: Any) -> str:
    if url is None:
        url = _env("DATABRICKS_BASE_URL", "DATABRICKS_HOST", "DATABRICKS_WORKSPACE_URL")
    if not url:
        raise ConfigurationError("DATABRICKS_HOST is not set. Pass base_url or set DATABRICKS_WORKSPACE_URL.")
    return str(url).rstrip("/").removesuffix("/serving-endpoints") + "/serving-endpoints"


@_builder(*_CHAT_URLS)
def _build_openai_compatible(config: _BuilderOptions) -> InstructorType:
    import openai

    provider = ALIAS_TO_PROVIDER[config["provider"]]
    name, kwargs = provider.value, config["kwargs"]
    key = config["api_key"]
    endpoint = OPENAI_ENDPOINTS.get(provider)
    # An empty URL must never route a gateway key to the OpenAI SDK's default.
    url = kwargs.pop("base_url", None) or config.get("default_base_url") or _CHAT_URLS[name]
    if provider is Provider.ANYSCALE and not url:
        raise ConfigurationError("Pass base_url for your Anyscale deployment.")
    default_mode = config.get("default_mode", endpoint.default_mode if endpoint else Mode.TOOLS)
    sdk = _http(kwargs, *_OPENAI_KEYS)
    if name in ("openai", "databricks"):
        factory: ProviderBuilder = api.from_openai
        if name == "databricks":
            key = _key(key, "DATABRICKS_TOKEN", "DATABRICKS_API_KEY")
            url = _workspace_url(url)
            sdk.update(_take(kwargs, "app_info"))
    elif name == "ollama":
        key = key or "ollama"
        model = config["model_name"].lower()
        default_mode = Mode.TOOLS if _OLLAMA_TOOLS.search(model) else Mode.JSON
        factory = _factory("openai")
    else:
        env_var = config.get("env_var", endpoint.key_variables if endpoint else ())
        names = (env_var,) if isinstance(env_var, str) else env_var
        key = _key(key, *(names or (f"{name.upper()}_API_KEY",)))
        factory = _factory(name, config.get("factory_name"))
        if name == "perplexity":
            default_mode = None
    cls = openai.AsyncOpenAI if config["async_client"] else openai.OpenAI
    return _bind(factory, cls(api_key=key, base_url=url, **sdk), config, default_mode)


def _native_options(name: str, kwargs: Payload) -> Payload:
    if name == "cohere":
        return _take(
            kwargs,
            "base_url",
            "environment",
            "client_name",
            "timeout",
            "httpx_client",
            "thread_pool_executor",
            "log_warning_experimental_features",
        )
    if name == "xai":
        return _take(kwargs, "api_host", "channel_options", "metadata", "timeout", "use_insecure_channel")
    options = _http(kwargs, "base_url")
    if name == "cerebras":
        options["warm_tcp_connection"] = kwargs.pop("warm_tcp_connection", False)
    elif name == "fireworks":
        options.update(_take(kwargs, "account_id"))
    elif name == "anthropic":
        options.update(_take(kwargs, "auth_token", "credentials", "webhook_key", "profile"))
        headers = options.get("default_headers") or {}
        options["default_headers"] = {"User-Agent": f"instructor/{__version__}", **headers}
        kwargs.setdefault("max_tokens", 4096)
    return options


@_builder("anthropic", "cohere", "groq", "writer", "cerebras", "fireworks", "xai")
def _build_native(config: _BuilderOptions) -> InstructorType:
    provider = ALIAS_TO_PROVIDER[config["provider"]]
    name = provider.value
    module = PROVIDER_SPECS[provider].sdk_module
    assert module
    if name == "xai":
        module += ".aio.client" if config["async_client"] else ".sync.client"
        symbol = "Client"
    else:
        symbol = ("Async" if config["async_client"] else "") + ("ClientV2" if name == "cohere" else name.capitalize())
    sdk = __import__(module, fromlist=[symbol])
    client_type = getattr(sdk, symbol, None)
    if client_type is None:
        raise ConfigurationError(f"Upgrade the {name} SDK. {module} does not expose {symbol}.")
    options = _native_options(name, config["kwargs"])
    default = Mode.TOOLS if name in ("cohere", "anthropic", "xai") else None
    return _bind(_factory(name), client_type(api_key=config["api_key"], **options), config, default)


@_builder("genai", "generative-ai", "gemini", "vertexai")
def _build_google(config: _BuilderOptions) -> InstructorType:
    name, kwargs = config["provider"], config["kwargs"]
    if name == "generative-ai":
        warn_deprecated("The 'generative-ai' provider is deprecated. Use 'google' instead.")
    import google.genai as genai

    vertex = kwargs.pop("vertexai", name == "vertexai")
    if name == "vertexai" and not vertex:
        raise ConfigurationError("The vertexai/ prefix requires the Vertex AI backend.")
    sdk = _take(kwargs, "debug_config", "http_options", "credentials", "project", "location")
    if name == "vertexai":
        if not sdk.setdefault("project", environ.get("GOOGLE_CLOUD_PROJECT")):
            raise ValueError("Project ID is required for Vertex AI. Set GOOGLE_CLOUD_PROJECT or pass project.")
        sdk.setdefault("location", environ.get("GOOGLE_CLOUD_LOCATION", "us-central1"))
    # Project-based Vertex requests use ADC. Never supply an ambient Developer API key.
    key = config["api_key"] or (None if vertex else environ.get("GOOGLE_API_KEY"))
    client = genai.Client(vertexai=vertex, api_key=key, **sdk)
    config["model_name"] = kwargs.pop("model", config["model_name"])
    kwargs["use_async"] = config["async_client"]
    return _bind(api.from_genai, client, config, Mode.JSON if name == "gemini" else Mode.TOOLS)


@_builder("mistral")
def _build_mistral(config: _BuilderOptions) -> InstructorType:
    from instructor.v2.providers._mistral_sdk import load_mistral_client_type

    cls = load_mistral_client_type()
    if cls is None:
        raise ImportError("Mistral client class is unavailable", name="mistralai")
    key = _key(config["api_key"], "MISTRAL_API_KEY", error=ValueError)
    config["kwargs"]["use_async"] = config["async_client"]
    return _bind(_factory("mistral"), cls(api_key=key), config, None)


@_builder("bedrock")
def _build_bedrock(config: _BuilderOptions) -> InstructorType:
    from instructor.v2.providers.bedrock.client import _runtime_client, from_bedrock

    kwargs = config["kwargs"]
    keys = ("aws_access_key_id", "aws_secret_access_key", "aws_session_token")
    sdk = {key: value for key in keys if (value := environ.get(key.upper())) is not None}
    sdk.update(_take(kwargs, *keys))
    sdk["region_name"] = kwargs.pop("region", environ.get("AWS_DEFAULT_REGION", "us-east-1"))
    client = _runtime_client(config["api_key"], sdk)
    kwargs["async_client"] = config["async_client"]
    name = config["model_name"].lower()
    default = Mode.TOOLS if "anthropic" in name or "claude" in name else Mode.MD_JSON
    return _bind(from_bedrock, client, config, default)


@_builder("litellm")
def _build_litellm(config: _BuilderOptions) -> InstructorType:
    from litellm import acompletion, completion

    create = acompletion if config["async_client"] else completion
    if key := config["api_key"]:
        create = partial(create, api_key=key)
    return _factory("litellm")(create, mode=config["mode"] or Mode.TOOLS, **config["kwargs"])


# Older integrations also import the individual builders. Keep the names and
# keyword contract without duplicating provider selection and SDK setup.
_build_anthropic = _build_cohere = _build_groq = _build_writer = _build_native
_build_cerebras = _build_fireworks = _build_xai = _build_native
_build_anyscale = _build_together = _build_perplexity = _build_openai_compatible
_build_openai = _build_databricks = _build_ollama = _build_openai_compatible
_build_openrouter = _build_deepseek = _build_openai_compatible
_build_generative_ai = _build_gemini = _build_vertexai = _build_google
