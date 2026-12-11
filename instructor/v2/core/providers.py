"""Provider detection and registry utilities."""

from enum import Enum

from instructor.v2.core.mode import DEPRECATED_TO_CORE
from instructor.v2.core.mode import Mode as Mode


class Provider(Enum):
    """Supported provider identifiers."""

    OPENAI = "openai"
    AZURE_OPENAI = "azure_openai"
    VERTEXAI = "vertexai"
    ANTHROPIC = "anthropic"
    ZHIPUAI = "zhipuai"
    ZAI = "zai"
    HUBRIS = "hubris"
    ATLASCLOUD = "atlascloud"
    REQUESTY = "requesty"
    SARVAM = "sarvam"
    ORCAROUTER = "orcarouter"
    MINIMAX = "minimax"
    MANIFEST = "manifest"
    ANYSCALE = "anyscale"
    TOGETHER = "together"
    GROQ = "groq"
    MISTRAL = "mistral"
    COHERE = "cohere"
    GEMINI = "gemini"
    GENAI = "genai"
    DATABRICKS = "databricks"
    CEREBRAS = "cerebras"
    DEEPSEEK = "deepseek"
    FIREWORKS = "fireworks"
    WRITER = "writer"
    XAI = "xai"
    OLLAMA = "ollama"
    LITELLM = "litellm"
    GOOGLE = "google"
    GENERATIVE_AI = "generative-ai"
    UNKNOWN = "unknown"
    BEDROCK = "bedrock"
    PERPLEXITY = "perplexity"
    OPENROUTER = "openrouter"


# Provider-specific legacy names use the provider enum prefix. Generic
# modes such as FUNCTIONS must continue to respect the caller's default.
_LEGACY_PROVIDERS = {
    mode: Provider[_prefix]
    for mode in DEPRECATED_TO_CORE
    if (_prefix := mode.name.partition("_")[0]) in Provider.__members__
}
_LEGACY_PROVIDERS.update({Mode.AZURE_TOOLS: Provider.AZURE_OPENAI, Mode.AZURE_JSON: Provider.AZURE_OPENAI})


def provider_from_mode(mode: Mode, default: Provider = Provider.OPENAI) -> Provider:
    """Infer provider from a provider-specific Mode."""
    return _LEGACY_PROVIDERS.get(mode, default)


def normalize_mode_for_provider(mode: Mode, _provider: Provider) -> Mode:
    """Apply provider-specific mode overrides before registry lookup."""
    return _resolve(mode, _provider)[1]


def _resolve(mode: Mode, provider: Provider) -> tuple[Provider, Mode]:
    from .registry import normalize_mode

    provider = provider_from_mode(mode, provider)
    return provider, normalize_mode(provider, mode)


def get_provider(base_url: str) -> Provider:
    """Detect exact gateway hosts or legacy provider names in a host or proxy path."""
    from urllib.parse import urlsplit

    from .openai_endpoints import ENDPOINT_HOSTS, LEGACY_HOST_NAMES

    url = str(base_url).lower()
    try:
        parts = urlsplit(url if "://" in url or url.startswith("/") else "//" + url)
        host = parts.hostname or ""
        if host == "localhost" and parts.port == 11434:
            return Provider.OLLAMA
    except ValueError:
        return Provider.UNKNOWN
    if host in ENDPOINT_HOSTS:
        return ENDPOINT_HOSTS[host]
    if host == "x.ai" or host.endswith(".x.ai"):
        return Provider.XAI
    for component in (host, parts.path):
        for name, provider in LEGACY_HOST_NAMES.items():
            if name in component:
                return provider
    return Provider.UNKNOWN
