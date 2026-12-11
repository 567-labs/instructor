"""Public factory. Load provider configuration only on the first call."""

from __future__ import annotations

import sys
from typing import Any, Literal

import instructor as api

if sys.version_info >= (3, 11):
    from typing import Unpack, overload
else:
    from typing_extensions import Unpack, overload


@overload
def from_provider(
    model: str,
    async_client: Literal[False] = False,
    cache: None = None,
    *,
    mode: Literal[api.Mode.DECISIONS],
    **kwargs: Any,
) -> api.DecisionsClient: ...


@overload
def from_provider(
    model: str, async_client: Literal[True], cache: None = None, *, mode: Literal[api.Mode.DECISIONS], **kwargs: Any
) -> api.AsyncDecisionsClient: ...


@overload
def from_provider(
    model: api.KnownModelName | str,
    async_client: Literal[False] = False,
    cache: api.BaseCache | None = None,
    mode: api.Mode | None = None,
    **kwargs: Unpack[api.RequestOptions],
) -> api.Instructor: ...


@overload
def from_provider(
    model: api.KnownModelName | str,
    async_client: Literal[True] = True,
    cache: api.BaseCache | None = None,
    mode: api.Mode | None = None,
    **kwargs: Unpack[api.RequestOptions],
) -> api.AsyncInstructor: ...


def from_provider(
    model: str | api.KnownModelName,
    async_client: bool = False,
    cache: api.BaseCache | None = None,
    mode: api.Mode | None = None,
    **kwargs: Any,
) -> api.Instructor | api.AsyncInstructor | api.DecisionsClient | api.AsyncDecisionsClient:
    """Bind a provider/model name to a sync or async client.

    Choose a provider extra such as instructor[openai] or instructor[anthropic].
    Mode.DECISIONS selects a decision endpoint. Other modes support caching.
    """
    from .v2.auto_client import _PROVIDER_BUILDERS, logger, supported_providers
    from .v2.core.errors import ConfigurationError
    from .v2.core.mode import Mode

    if cache is not None:
        kwargs["cache"] = cache

    provider, model_name = split_model(model, ConfigurationError)
    provider_info = {"provider": provider, "operation": "initialize"}
    logger.info("Initializing %s provider with model %s", provider, model_name, extra=provider_info)
    api_key = kwargs.pop("api_key", None)
    if mode is Mode.DECISIONS:
        from instructor.decisions.client import from_decisions_provider

        return from_decisions_provider(provider, model_name, async_client=async_client, api_key=api_key, **kwargs)

    builder = _PROVIDER_BUILDERS.get(provider)
    if builder is None:
        logger.error(
            "Error initializing %s client: unsupported provider", provider, extra={**provider_info, "status": "error"}
        )
        raise ConfigurationError(f"Unsupported provider: {provider}. Supported providers are: {supported_providers}")

    # With LiteLLM the model is a per-completion default. There is no SDK client.
    if provider == "litellm":
        kwargs["model"] = model_name
    return builder(
        provider=provider,
        model_name=model_name,
        async_client=async_client,
        mode=mode,
        api_key=api_key,
        kwargs=kwargs,
        provider_info=provider_info,
    )


def split_model(model: str, error: type[Exception] = ValueError) -> tuple[str, str]:
    provider, _, model_name = model.partition("/")
    if not provider or not model_name:
        raise error(
            'Model string must be in format "provider/model-name" with both parts non-empty (e.g. "openai/gpt-6-luna")'
        )

    return provider, model_name
