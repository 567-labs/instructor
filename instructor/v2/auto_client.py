from __future__ import annotations

import importlib
import logging
import re
import warnings
from collections.abc import Callable
from functools import partial
from os import environ
from typing import Any, Protocol, Union

from typing_extensions import NotRequired, TypedDict, Unpack

import instructor as api
from instructor import __version__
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
    package = {"writerai": "writer-sdk", "fireworks": "fireworks-ai", "vertexai": "google-cloud-aiplatform"}.get(
        sdk, sdk.replace(".", "-")
    )
    extra = name if name in ("writer", "vertexai", "bedrock", "mistral") else package
    install = "google-generativeai" if name == "gemini" else f"'instructor[{extra}]'"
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
    key = config["api_key"] or environ.get("AZURE_OPENAI_API_KEY")
    sdk = _http(kwargs, *_OPENAI_KEYS, "azure_deployment", "azure_ad_token", "azure_ad_token_provider")
    token = sdk.get("azure_ad_token") or sdk.get("azure_ad_token_provider") or environ.get("AZURE_OPENAI_AD_TOKEN")
    if not key and not token:
        raise ConfigurationError("AZURE_OPENAI_API_KEY is not set. Supply a key or an Azure AD token.")
    endpoint = kwargs.pop("azure_endpoint", environ.get("AZURE_OPENAI_ENDPOINT"))
    if not endpoint:
        raise ConfigurationError("AZURE_OPENAI_ENDPOINT is not set. Pass azure_endpoint.")
    cls = AsyncAzureOpenAI if config["async_client"] else AzureOpenAI
    client = cls(api_key=key, azure_endpoint=endpoint, api_version=kwargs.pop("api_version", "2024-02-01"), **sdk)
    return _bind(_factory(config["provider"]), client, config)


_CHAT_URLS = {
    **{p.value: e.base_url for p, e in OPENAI_ENDPOINTS.items()},
    "openai": None,
    "databricks": None,
    "anyscale": "https://api.endpoints.anyscale.com/v1",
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
    if name == "fireworks" and not hasattr(sdk, symbol):
        # Fireworks 0.x exposes the SDK in a submodule.
        from fireworks import client as sdk
    factory = _factory(name)
    options: Payload = {"api_key": config["api_key"]}
    if name == "anthropic":
        kwargs = config["kwargs"]
        options.update(_http(kwargs, "base_url", "auth_token", "credentials", "webhook_key", "profile"))
        headers = options.get("default_headers") or {}
        options["default_headers"] = {"User-Agent": f"instructor/{__version__}", **headers}
        kwargs.setdefault("max_tokens", 4096)
    default = Mode.TOOLS if name in ("cohere", "anthropic", "xai") else None
    return _bind(factory, getattr(sdk, symbol)(**options), config, default)


@_builder("genai", "generative-ai")
def _build_google(config: _BuilderOptions) -> InstructorType:
    legacy = config["provider"] == "generative-ai"
    if legacy:
        warnings.warn(
            "The 'generative-ai' provider is deprecated. Use 'google' instead.", DeprecationWarning, stacklevel=3
        )
    import google.genai as genai

    kwargs = config["kwargs"]
    sdk = _take(kwargs, "debug_config", "http_options", "credentials", "project", "location")
    key = config["api_key"] or environ.get("GOOGLE_API_KEY")
    client = genai.Client(vertexai=kwargs.pop("vertexai", False), api_key=key, **sdk)
    config["model_name"] = kwargs.pop("model", config["model_name"])
    if not legacy or config["async_client"]:
        kwargs["use_async"] = config["async_client"]
    factory = _factory("google") if legacy else api.from_genai
    return _bind(factory, client, config)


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


@_builder("gemini", "vertexai")
def _build_legacy_google(config: _BuilderOptions) -> InstructorType:
    """Both legacy SDKs bind the model name to a GenerativeModel instance."""
    kwargs = config["kwargs"]
    if config["provider"] == "gemini":
        sdk = importlib.import_module("google.generativeai")
        if key := config["api_key"] or environ.get("GOOGLE_API_KEY"):
            sdk.configure(api_key=key)
        factory, default = _factory("gemini"), Mode.MD_JSON
    else:
        warnings.warn(
            "The 'vertexai' provider is deprecated. Use 'google' with vertexai=True instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        import vertexai
        import vertexai.generative_models as sdk

        project = kwargs.pop("project", environ.get("GOOGLE_CLOUD_PROJECT"))
        if not project:
            raise ValueError("Project ID is required for Vertex AI. Set GOOGLE_CLOUD_PROJECT or pass project.")
        location = kwargs.pop("location", environ.get("GOOGLE_CLOUD_LOCATION", "us-central1"))
        vertexai.init(project=project, location=location, credentials=kwargs.pop("credentials", None))
        factory, default = api.from_vertexai, Mode.TOOLS
    client = sdk.GenerativeModel(config["model_name"])
    return factory(client, mode=config["mode"] or default, use_async=config["async_client"], **kwargs)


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
_build_generative_ai = _build_google
_build_gemini = _build_vertexai = _build_legacy_google
