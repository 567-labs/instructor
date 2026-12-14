"""Model suggestions. An unlisted provider/model string remains a valid input."""

from typing import Literal, TypeVar, get_args

from typing_extensions import TypeAliasType

_Policy = TypeVar("_Policy", bound=str)


def _policies(provider: str, groups: dict[_Policy, object]) -> dict[str, _Policy]:
    """Build routing rules from the same Literal types used for editor suggestions."""
    rules = {}
    entries = ((name, policy) for policy, models in groups.items() for name in get_args(models))
    for name, policy in entries:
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
    "groq/openai/gpt-oss-20b",
    "mistral/mistral-small-latest",
    "fireworks/accounts/fireworks/models/kimi-k2p5",
    "cerebras/gpt-oss-120b",
    "writer/palmyra-x6",
    "xai/grok-4.20-reasoning",
    "perplexity/sonar",
    "deepseek/deepseek-flash",
    "openrouter/google/gemini-3.8-flash",
    "together/Qwen/Qwen3.8-Flash",
    "bedrock/global.anthropic.claude-haiku-5-5",
    "azure_openai/my-deployment",
]
_ChatNone = Literal[
    "openai/gpt-5.4",
    "openai/gpt-5.4-mini",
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
    "openai/gpt-5.5-pro",
]
_LegacyChat = Literal["openai/gpt-5.4-nano"]
_RetiredText = Literal["openai/o1-pro", "openai/o3-pro", "openai/gpt-5-pro"]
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
    "KnownModelName", Literal[_Examples, _ChatNone, _ResponsesText, _ResponsesFunction, _ClaudeAuto]
)
