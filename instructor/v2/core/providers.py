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


def provider_from_mode(mode: Mode, default: Provider = Provider.OPENAI) -> Provider:
    """Infer provider from a provider-specific Mode."""
    mapping = {
        Mode.ANTHROPIC_TOOLS: Provider.ANTHROPIC,
        Mode.ANTHROPIC_JSON: Provider.ANTHROPIC,
        Mode.ANTHROPIC_PARALLEL_TOOLS: Provider.ANTHROPIC,
        Mode.ANTHROPIC_REASONING_TOOLS: Provider.ANTHROPIC,
        Mode.COHERE_TOOLS: Provider.COHERE,
        Mode.COHERE_JSON_SCHEMA: Provider.COHERE,
        Mode.SARVAM_TOOLS: Provider.SARVAM,
        Mode.SARVAM_JSON: Provider.SARVAM,
        Mode.MINIMAX_TOOLS: Provider.MINIMAX,
        Mode.MINIMAX_JSON: Provider.MINIMAX,
        Mode.MISTRAL_TOOLS: Provider.MISTRAL,
        Mode.MISTRAL_STRUCTURED_OUTPUTS: Provider.MISTRAL,
        Mode.VERTEXAI_TOOLS: Provider.VERTEXAI,
        Mode.VERTEXAI_JSON: Provider.VERTEXAI,
        Mode.VERTEXAI_PARALLEL_TOOLS: Provider.VERTEXAI,
        Mode.GEMINI_TOOLS: Provider.GEMINI,
        Mode.GEMINI_JSON: Provider.GEMINI,
        Mode.GENAI_TOOLS: Provider.GENAI,
        Mode.GENAI_JSON: Provider.GENAI,
        Mode.GENAI_STRUCTURED_OUTPUTS: Provider.GENAI,
        Mode.XAI_TOOLS: Provider.XAI,
        Mode.XAI_JSON: Provider.XAI,
        Mode.CEREBRAS_TOOLS: Provider.CEREBRAS,
        Mode.CEREBRAS_JSON: Provider.CEREBRAS,
        Mode.FIREWORKS_TOOLS: Provider.FIREWORKS,
        Mode.FIREWORKS_JSON: Provider.FIREWORKS,
        Mode.WRITER_TOOLS: Provider.WRITER,
        Mode.WRITER_JSON: Provider.WRITER,
        Mode.BEDROCK_TOOLS: Provider.BEDROCK,
        Mode.BEDROCK_JSON: Provider.BEDROCK,
        Mode.PERPLEXITY_JSON: Provider.PERPLEXITY,
        Mode.OPENROUTER_STRUCTURED_OUTPUTS: Provider.OPENROUTER,
        Mode.AZURE_TOOLS: Provider.AZURE_OPENAI,
        Mode.AZURE_JSON: Provider.AZURE_OPENAI,
    }
    return mapping.get(mode, default)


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
        if hostname is None and normalized and not normalized.startswith("/"):
            # Accept scheme-less inputs such as "api.openai.com/v1"; parsing with a
            # synthetic "//" authority ends the host at a path, query or fragment.
            hostname = urlsplit("//" + normalized).hostname
    except ValueError:
        hostname = None
    if hostname is not None and hostname.endswith("."):
        # A trailing dot marks a fully-qualified DNS name.
        hostname = hostname[:-1]
    valid_host = bool(hostname) and all(hostname.split("."))
    if hostname in ENDPOINT_HOSTS:
        return ENDPOINT_HOSTS[hostname]
    # Azure Databricks workspaces use *.azuredatabricks.net and AWS workspaces use
    # *.databricks.com. Match the host so a deployment name or query value that
    # happens to contain "databricks" cannot override another provider.
    if valid_host and (
        hostname == "databricks.com"
        or hostname.endswith(".databricks.com")
        or hostname.endswith(".azuredatabricks.net")
    ):
        return Provider.DATABRICKS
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
