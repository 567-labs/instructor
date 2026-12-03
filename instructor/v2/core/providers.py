"""Provider detection and registry utilities.

This module contains provider-related enums and detection logic.
"""

from enum import Enum
from urllib.parse import urlsplit

from instructor.v2.core.mode import DEPRECATED_TO_CORE, Mode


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
_LEGACY_PROVIDERS.update(
    {Mode.AZURE_TOOLS: Provider.AZURE_OPENAI, Mode.AZURE_JSON: Provider.AZURE_OPENAI}
)


def provider_from_mode(mode: Mode, default: Provider = Provider.OPENAI) -> Provider:
    """Infer provider from a provider-specific Mode."""
    return _LEGACY_PROVIDERS.get(mode, default)


def normalize_mode_for_provider(mode: Mode, _provider: Provider) -> Mode:
    """Apply provider-specific mode overrides before registry lookup."""
    if mode in DEPRECATED_TO_CORE:
        Mode.warn_deprecated_mode(mode)
        return DEPRECATED_TO_CORE[mode]
    return mode


def get_provider(base_url: str) -> Provider:
    """
    Detect the provider based on the base URL.

    Args:
        base_url: The base URL to analyze

    Returns:
        Provider: The detected provider enum value
    """
    from instructor.v2.core.openai_endpoints import ENDPOINT_HOSTS

    normalized = str(base_url).lower()
    try:
        hostname = urlsplit(normalized).hostname
    except ValueError:
        hostname = None
    if hostname in ENDPOINT_HOSTS:
        return ENDPOINT_HOSTS[hostname]
    providers = (
        ("azure", Provider.AZURE_OPENAI),
        ("anyscale", Provider.ANYSCALE),
        ("together", Provider.TOGETHER),
        ("anthropic", Provider.ANTHROPIC),
        ("cerebras", Provider.CEREBRAS),
        ("fireworks", Provider.FIREWORKS),
        ("groq", Provider.GROQ),
        ("openai", Provider.OPENAI),
        ("mistral", Provider.MISTRAL),
        ("cohere", Provider.COHERE),
        ("generative-ai", Provider.GENERATIVE_AI),
        ("vertexai", Provider.VERTEXAI),
        ("gemini", Provider.GEMINI),
        ("genai", Provider.GENAI),
        ("google", Provider.GOOGLE),
        ("databricks", Provider.DATABRICKS),
        ("deepseek", Provider.DEEPSEEK),
        ("bedrock", Provider.BEDROCK),
        ("writer", Provider.WRITER),
        ("perplexity", Provider.PERPLEXITY),
        ("ollama", Provider.OLLAMA),
        ("localhost:11434", Provider.OLLAMA),
        ("litellm", Provider.LITELLM),
        ("openrouter", Provider.OPENROUTER),
        ("x.ai", Provider.XAI),
        ("xai", Provider.XAI),
    )
    for token, provider in providers:
        if token in normalized:
            return provider
    return Provider.UNKNOWN
