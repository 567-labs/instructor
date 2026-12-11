"""Model suggestions. An unlisted provider/model string remains a valid input."""

from typing import Literal, TypeVar, get_args

from typing_extensions import TypeAliasType

_Policy = TypeVar("_Policy", bound=str)


def _policies(provider: str, groups: dict[_Policy, object]) -> dict[str, _Policy]:
    """Build routing rules from the same Literal types used for editor suggestions."""
    rules = {}
    for policy, models in groups.items():
        for name in get_args(models):
            prefix, _, family = name.partition("/")
            if prefix != provider or not family or family in rules:
                raise ValueError(f"Invalid or duplicate {provider} model rule for {name!r}")
            rules[family] = policy
    return rules


_Luna = Literal["openai/gpt-6-luna"]
_Haiku = Literal["anthropic/claude-haiku-5-5"]
_Examples = Literal[
    _Luna,
    _Haiku,
    "google/gemini-3.8-flash",
    "cohere/command-a-03-2025",
    "groq/llama-3.3-70b-versatile",
    "mistral/mistral-small-latest",
    "fireworks/accounts/fireworks/models/kimi-k2p5",
    "cerebras/gpt-oss-120b",
    "writer/palmyra-x5",
    "xai/grok-4.20-reasoning",
    "perplexity/sonar",
    "deepseek/deepseek-v4-flash",
    "openrouter/google/gemini-3.8-flash",
    "together/meta-llama/Llama-3.3-70B-Instruct-Turbo",
    "bedrock/global.anthropic.claude-haiku-5-5",
    "azure_openai/gpt-4o-mini",
]
_ChatNone = Literal[
    "openai/gpt-5.4",
    "openai/gpt-5.4-mini",
    "openai/gpt-5.4-nano",
    "openai/gpt-5.5",
    "openai/gpt-5.6",
    "openai/gpt-5.6-sol",
    "openai/gpt-5.6-terra",
    "openai/gpt-5.6-luna",
    "openai/gpt-6-sol",
    _Luna,
]
_ResponsesText = Literal[
    "openai/gpt-6-astra",
    "openai/gpt-6.1-sol",
    "openai/gpt-6.1-terra",
    "openai/gpt-6.2-sol",
    "openai/gpt-6.2-astra",
    "openai/gpt-5-pro",
    "openai/gpt-5.5-pro",
    "openai/o1-pro",
    "openai/o3-pro",
]
_ResponsesFunction = Literal["openai/gpt-5.2-pro", "openai/gpt-5.4-pro"]
_ClaudeAuto = Literal[
    "anthropic/claude-opus-5-5",
    "anthropic/claude-sonnet-5-5",
    "anthropic/claude-fable-5-1",
    "anthropic/claude-fable-5-2",
    "anthropic/claude-mythos-5-1",
    "anthropic/claude-mythos-5-2",
]

# Keep the examples, provider contract tests and editor suggestions in sync.
_EXAMPLES: dict[str, str] = {model.partition("/")[0]: model for model in get_args(_Examples)}
_OPENAI_MODEL = _EXAMPLES["openai"].partition("/")[2]

KnownModelName = TypeAliasType(
    "KnownModelName",
    Literal[
        _Examples,
        _ChatNone,
        _ResponsesText,
        _ResponsesFunction,
        _ClaudeAuto,
        # Anthropic Models
        "anthropic/claude-opus-4-0-20250514",
        "anthropic/claude-sonnet-4-0-20250514",
        "anthropic/claude-sonnet-4-6",
        "anthropic/claude-3-5-haiku-20241022",
        "anthropic/claude-3-7-sonnet-latest",
        "anthropic/claude-3-7-sonnet-20250219",
        "anthropic/claude-3-5-sonnet-latest",
        "anthropic/claude-3-5-sonnet-20241022",
        "anthropic/claude-3-5-sonnet-20240620",
        "anthropic/claude-3-5-haiku-latest",
        "anthropic/claude-3-opus-latest",
        "anthropic/claude-3-opus-20240229",
        "anthropic/claude-haiku-4-5-20251001",
        # Cohere Models - https://docs.cohere.com/docs/models
        "cohere/c4ai-aya-expanse-32b",
        "cohere/c4ai-aya-expanse-8b",
        "cohere/command",
        "cohere/command-light",
        "cohere/command-light-nightly",
        "cohere/command-nightly",
        "cohere/command-r7b-12-2024",
        "cohere/command-a-translate-08-2025",
        "cohere/command-a-reasoning-08-2025",
        "cohere/command-r",  # deprecated 2025-09-15
        "cohere/command-r-03-2024",  # deprecated 2025-09-15
        "cohere/command-r-08-2024",
        "cohere/command-r-plus",  # deprecated 2025-09-15
        "cohere/command-r-plus-04-2024",  # deprecated 2025-09-15
        "cohere/command-r-plus-08-2024",
        # OpenAI Models
        "openai/gpt-3.5-turbo",
        "openai/gpt-3.5-turbo-0125",
        "openai/gpt-3.5-turbo-1106",
        "openai/gpt-3.5-turbo-16k",
        "openai/gpt-4",
        "openai/gpt-4-0125-preview",
        "openai/gpt-4-0613",
        "openai/gpt-4-1106-preview",
        "openai/gpt-4-32k",
        "openai/gpt-4-32k-0613",
        "openai/gpt-4-turbo",
        "openai/gpt-4-turbo-2024-04-09",
        "openai/gpt-4-turbo-preview",
        "openai/gpt-4.1",
        "openai/gpt-4.1-2025-04-14",
        "openai/gpt-4.1-mini",
        "openai/gpt-4.1-mini-2025-04-14",
        "openai/gpt-4.1-nano",
        "openai/gpt-4.1-nano-2025-04-14",
        "openai/gpt-4o",
        "openai/gpt-4o-2024-05-13",
        "openai/gpt-4o-2024-08-06",
        "openai/gpt-4o-2024-11-20",
        "openai/gpt-4o-audio-preview",
        "openai/gpt-4o-audio-preview-2024-10-01",
        "openai/gpt-4o-audio-preview-2024-12-17",
        "openai/gpt-4o-mini",
        "openai/gpt-4o-mini-2024-07-18",
        "openai/o1",
        "openai/o1-2024-12-17",
        "openai/o1-mini",
        "openai/o1-mini-2024-09-12",
        "openai/o1-preview",
        "openai/o1-preview-2024-09-12",
        "openai/o3",
        "openai/o3-2025-04-16",
        "openai/o3-mini",
        "openai/o3-mini-2025-01-31",
        "openai/o4-mini",
        "openai/o4-mini-2025-04-16",
        # Groq Models
        "groq/gemma2-9b-it",
        "groq/llama-3.1-8b-instant",
        "groq/llama3-70b-8192",
        "groq/llama3-8b-8192",
        "groq/qwen-qwq-32b",
        # Mistral
        "mistral/codestral-latest",
        "mistral/mistral-large-latest",
        "mistral/pixtral-large-latest",
        "mistral/mistral-saba-latest",
        "mistral/ministral-3b-latest",
        "mistral/ministral-8b-latest",
        # Google Models
        "google/gemini-3-flash",
        "google/gemini-3-flash-8b",
        "google/gemini-1.5-pro",
        "google/gemini-2.0-flash-exp",
        "google/gemini-2.0-flash-thinking-exp-01-21",
        "google/gemini-exp-1206",
        "google/gemini-2.0-flash",
        "google/gemini-2.0-flash-lite-preview-02-05",
        "google/gemini-2.0-pro-exp-02-05",
        "google/gemini-2.5-flash-preview-04-17",
        "google/gemini-2.5-pro-exp-03-25",
        "google/gemini-2.5-pro-preview-03-25",
        # VertexAI Models
        "vertexai/gemini-3-flash",
        "vertexai/gemini-1.5-pro",
        "vertexai/gemini-2.0-flash-exp",
        "vertexai/gemini-2.0-flash-001",
        "vertexai/gemini-2.0-flash-lite",
        "vertexai/gemini-2.5-pro-preview-03-25",
        "vertexai/gemini-2.5-pro-exp-03-25",
        "vertexai/gemini-2.5-flash-preview-04-17",
        # Generative AI models
        "generative-ai/gemini-3-flash",
        "generative-ai/gemini-3-flash-8b",
        "generative-ai/gemini-1.5-pro",
        "generative-ai/gemini-2.0-flash-exp",
        "generative-ai/gemini-2.0-flash-thinking-exp-01-21",
        "generative-ai/gemini-exp-1206",
        "generative-ai/gemini-2.0-flash",
        "generative-ai/gemini-2.0-flash-lite-preview-02-05",
        "generative-ai/gemini-2.0-pro-exp-02-05",
        "generative-ai/gemini-2.5-flash-preview-04-17",
        "generative-ai/gemini-2.5-pro-exp-03-25",
        "generative-ai/gemini-2.5-pro-preview-03-25",
        # Fireworks AI
        "fireworks/accounts/fireworks/models/llama4-maverick-instruct-basic",
        "fireworks/accounts/fireworks/models/llama-v3p1-405b-instruct",
        "fireworks/accounts/fireworks/models/llama4-scout-instruct-basic",
        "fireworks/accounts/fireworks/models/qwen3-30b-a3b",
        "fireworks/accounts/fireworks/models/qwen3-235b-a22b",
        "fireworks/accounts/fireworks/models/deepseek-v3",
        "fireworks/accounts/fireworks/models/llama-v3p1-8b-instruct",
        "fireworks/accounts/fireworks/models/llama-v3p3-70b-instruct",
        # Cerebras
        "cerebras/llama-4-scout-17b-16e-instruct",
        "cerebras/llama3.1-8b",
        "cerebras/llama-3.3-70b",
        # Writer
        "writer/palmyra-x4",
        # Perplexity
        "perplexity/sonar-deep-research",
        "perplexity/sonar-reasoning-pro",
        "perplexity/sonar-pro",
        "perplexity/r1-1776",
        # XAI (Grok) Models
        "xai/grok-3",
        "xai/grok-3-fast",
        "xai/grok-3-mini",
        "xai/grok-3-mini-fast",
        # DeepSeek Models
        "deepseek/deepseek-chat",
        "deepseek/deepseek-reasoner",
    ],
)
