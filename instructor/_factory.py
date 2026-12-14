"""Public factory. Load provider configuration only on the first call."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, Literal

import instructor as api
from instructor.v2.core.mode import Mode

if sys.version_info >= (3, 11):
    from typing import Unpack, overload
else:
    from typing_extensions import Unpack, overload


# Literal branches let type checkers distribute a dynamic Mode between the two APIs.
if TYPE_CHECKING:
    from instructor.v2.core.mode import Mode as M

    ChatMode = (
        Literal[M.PARALLEL_TOOLS, M.TOOLS, M.JSON, M.JSON_SCHEMA, M.MD_JSON, M.RESPONSES_TOOLS]
        | Literal[M.FUNCTIONS, M.TOOLS_STRICT, M.JSON_O1, M.RESPONSES_TOOLS_WITH_INBUILT_TOOLS]
        | Literal[M.ANTHROPIC_TOOLS, M.ANTHROPIC_REASONING_TOOLS, M.ANTHROPIC_JSON, M.ANTHROPIC_PARALLEL_TOOLS]
        | Literal[M.GENAI_TOOLS, M.GENAI_JSON, M.GENAI_STRUCTURED_OUTPUTS, M.GEMINI_JSON, M.GEMINI_TOOLS]
        | Literal[M.VERTEXAI_TOOLS, M.VERTEXAI_JSON, M.VERTEXAI_PARALLEL_TOOLS, M.AZURE_TOOLS, M.AZURE_JSON]
        | Literal[M.COHERE_TOOLS, M.COHERE_JSON_SCHEMA, M.MISTRAL_TOOLS, M.MISTRAL_STRUCTURED_OUTPUTS]
        | Literal[M.CEREBRAS_TOOLS, M.CEREBRAS_JSON, M.FIREWORKS_TOOLS, M.FIREWORKS_JSON]
        | Literal[M.SARVAM_TOOLS, M.SARVAM_JSON, M.MINIMAX_TOOLS, M.MINIMAX_JSON, M.XAI_JSON, M.XAI_TOOLS]
        | Literal[M.WRITER_TOOLS, M.WRITER_JSON, M.BEDROCK_TOOLS, M.BEDROCK_JSON]
        | Literal[M.PERPLEXITY_JSON, M.OPENROUTER_STRUCTURED_OUTPUTS]
    )
else:
    ChatMode = Mode

DecisionMode = Literal[Mode.DECISIONS]
Sync = Literal[False]
Async = Literal[True]


# With an omitted mode, the chat overloads must match first.
@overload
def from_provider(
    model: api.KnownModelName | str,
    async_client: Sync = ...,
    cache: api.BaseCache | None = None,
    mode: ChatMode | None = None,
    **kw: Unpack[api.RequestOptions],
) -> api.Instructor: ...


@overload
def from_provider(
    model: api.KnownModelName | str,
    async_client: Async,
    cache: api.BaseCache | None = None,
    mode: ChatMode | None = None,
    **kw: Unpack[api.RequestOptions],
) -> api.AsyncInstructor: ...


@overload
def from_provider(
    model: str,
    async_client: Sync = ...,
    cache: None = ...,
    mode: DecisionMode = ...,
    **kw: Unpack[api.DecisionsClient._Config],
) -> api.DecisionsClient: ...


@overload
def from_provider(
    model: str,
    async_client: Async,
    cache: None = ...,
    mode: DecisionMode = ...,
    **kw: Unpack[api.AsyncDecisionsClient._Config],
) -> api.AsyncDecisionsClient: ...


@overload
def from_provider(
    model: str,
    async_client: Sync = ...,
    cache: None = ...,
    mode: Mode | None = ...,
    **kw: Unpack[api.DecisionsClient._Config],
) -> api.Instructor | api.DecisionsClient: ...


@overload
def from_provider(
    model: str,
    async_client: Async,
    cache: None = ...,
    mode: Mode | None = ...,
    **kw: Unpack[api.AsyncDecisionsClient._Config],
) -> api.AsyncInstructor | api.AsyncDecisionsClient: ...


def from_provider(
    model: str | api.KnownModelName,
    async_client: bool = False,
    cache: api.BaseCache | None = None,
    mode: Mode | None = None,
    **kwargs: Any,
) -> api.Instructor | api.AsyncInstructor | api.DecisionsClient | api.AsyncDecisionsClient:
    """Split at the first slash. The case-sensitive prefix selects the SDK and the rest is its model ID.

    An explicit mode overrides the provider default. Mode.DECISIONS uses a separate endpoint.
    """
    from .v2.core.errors import ConfigurationError

    if cache is not None:
        kwargs["cache"] = cache

    provider, model_name = split_model(model, ConfigurationError)
    api_key = kwargs.pop("api_key", None)
    if mode is Mode.DECISIONS:
        from instructor.decisions.client import from_decisions_provider

        return from_decisions_provider(provider, model_name, async_client=async_client, api_key=api_key, **kwargs)

    from .v2.auto_client import _create_client

    return _create_client(provider, model_name, async_client, mode, api_key, kwargs)


def split_model(model: str, error: type[Exception] = ValueError) -> tuple[str, str]:
    provider, _, model_name = model.partition("/")
    if not provider or not model_name:
        raise error(
            'Model string must be in format "provider/model-name" with both parts non-empty (e.g. "openai/gpt-6-luna")'
        )

    return provider, model_name
