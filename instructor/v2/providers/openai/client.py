"""OpenAI, Responses and compatible chat endpoints."""

from __future__ import annotations

from functools import partial
from typing import Any, Protocol, TypeAlias, Union, cast, overload

from typing_extensions import Unpack

import instructor as api
from instructor import _optional as sdk
from instructor._factory import ChatMode, DecisionMode
from instructor.v2.core.mode import RESPONSES_MODES
from instructor.v2.core.provider_specs import PROVIDER_SPECS
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.providers._clients import Async, Options, SDKFactory, Sync, check_type, name_factory

_OpenAI: TypeAlias = "sdk.openai.OpenAI"
_AsyncOpenAI: TypeAlias = "sdk.openai.AsyncOpenAI"
_Client = Union["_OpenAI", "_AsyncOpenAI"]


def map_chat_completion_to_response(messages, client, *args, **kwargs) -> Any:
    return client.responses.create(*args, input=messages, **kwargs)


async def async_map_chat_completion_to_response(messages, client, *args, **kwargs) -> Any:
    return await client.responses.create(*args, input=messages, **kwargs)


def _from_openai_compat(
    client: _Client, provider: Provider, mode: Mode = Mode.TOOLS, model: str | None = None, **kwargs: Any
) -> api.Instructor | api.AsyncInstructor:
    from instructor.v2.core.client import AsyncInstructor, Instructor
    from instructor.v2.core.patch import patch_v2
    from instructor.v2.core.registry import require_mode

    normalized_mode = require_mode(provider, mode)

    openai = sdk.openai
    check_type(client, (openai.OpenAI, openai.AsyncOpenAI))
    sync = isinstance(client, openai.OpenAI)

    if normalized_mode in RESPONSES_MODES:
        mapper = map_chat_completion_to_response if sync else async_map_chat_completion_to_response
        create = partial(mapper, client=client)
    else:
        create = client.chat.completions.create
    wrapper = Instructor if sync else AsyncInstructor
    result = wrapper._from_sdk(patch_v2, client, create, provider, normalized_mode, kwargs, default_model=model)
    result._openai = provider is Provider.OPENAI and normalized_mode not in RESPONSES_MODES
    return result


def _structured_responses(owner: api.Instructor[Any]) -> Any:
    """Bind the existing Responses methods lazily, without replacing the caller's Chat endpoint."""
    from instructor.v2.core.client import AsyncInstructor, AsyncResponse, Response
    from instructor.v2.core.patch import _create_wrapper
    from instructor.v2.providers.openai.handlers import _native_handler

    mapper = (
        async_map_chat_completion_to_response if isinstance(owner, AsyncInstructor) else map_chat_completion_to_response
    )
    endpoint = AsyncResponse(owner) if isinstance(owner, AsyncInstructor) else Response(owner)
    endpoint._native = _create_wrapper(
        partial(mapper, client=owner.client), owner.provider, Mode.RESPONSES_TOOLS, owner.default_model, _native_handler
    )
    return endpoint


def _openai_factory(provider: Provider) -> SDKFactory[_OpenAI, _AsyncOpenAI]:
    default = PROVIDER_SPECS[provider].default_mode()

    def factory(
        client: _Client, mode: Mode = default, model: str | None = None, **kwargs: Any
    ) -> api.Instructor | api.AsyncInstructor:
        return _from_openai_compat(client, provider, mode, model, **kwargs)

    name_factory(factory, provider)
    return cast("SDKFactory[_OpenAI, _AsyncOpenAI]", factory)


@overload
def from_openai(
    client: _OpenAI, mode: DecisionMode, model: str | None = None, *, timeout: float | None = ...
) -> api.DecisionsClient: ...


@overload
def from_openai(
    client: _AsyncOpenAI, mode: DecisionMode, model: str | None = None, *, timeout: float | None = ...
) -> api.AsyncDecisionsClient: ...


@overload
def from_openai(
    client: _OpenAI, mode: ChatMode = ..., model: str | None = None, **kw: Unpack[Options]
) -> api.Instructor: ...


@overload
def from_openai(
    client: _AsyncOpenAI, mode: ChatMode = ..., model: str | None = None, **kw: Unpack[Options]
) -> api.AsyncInstructor: ...


def from_openai(
    client: _Client, mode: Mode = Mode.TOOLS, model: str | None = None, **kwargs: Any
) -> api.Instructor | api.AsyncInstructor | api.DecisionsClient | api.AsyncDecisionsClient:
    """Wrap a Chat, Responses or Decisions client. Pass model to set a default."""
    if mode is Mode.DECISIONS:
        from instructor.decisions.client import from_openai_decisions

        return from_openai_decisions(client, model, **kwargs)
    return _from_openai_compat(client=client, provider=Provider.OPENAI, mode=mode, model=model, **kwargs)


class _GatewayFactory(Protocol):
    """Model names select sync or async. An SDK instance selects its own protocol."""

    @overload
    def __call__(
        self,
        model_or_client: str,
        mode: Mode | None = ...,
        model: None = ...,
        async_client: Sync = ...,
        **kw: Unpack[Options],
    ) -> api.Instructor: ...

    @overload
    def __call__(
        self,
        model_or_client: str,
        mode: Mode | None = ...,
        model: None = ...,
        async_client: Async = ...,
        **kw: Unpack[Options],
    ) -> api.AsyncInstructor: ...

    @overload
    def __call__(
        self, model_or_client: _OpenAI, mode: Mode | None = ..., model: str | None = None, **kw: Unpack[Options]
    ) -> api.Instructor: ...

    @overload
    def __call__(
        self, model_or_client: _AsyncOpenAI, mode: Mode | None = ..., model: str | None = None, **kw: Unpack[Options]
    ) -> api.AsyncInstructor: ...


def _gateway_factory(provider: Provider, mode_default: ChatMode | None = None) -> _GatewayFactory:
    default = PROVIDER_SPECS[provider].default_mode()

    def factory(
        model_or_client: str | _Client,
        mode: ChatMode | None = mode_default,
        model: str | None = None,
        async_client: bool = False,
        **kwargs: Any,
    ) -> api.Instructor | api.AsyncInstructor:
        if isinstance(model_or_client, str):
            return api.from_provider(
                f"{provider.value}/{model_or_client}", mode=mode, async_client=async_client, **kwargs
            )
        return _from_openai_compat(model_or_client, provider=provider, mode=mode or default, model=model, **kwargs)

    name_factory(factory, provider)
    factory.__doc__ = f"Use a {provider.value} model name or wrap an OpenAI-compatible SDK client."
    return cast(_GatewayFactory, factory)


from_anyscale = _gateway_factory(Provider.ANYSCALE, Mode.TOOLS)
from_together = _gateway_factory(Provider.TOGETHER, Mode.TOOLS)
from_databricks = _gateway_factory(Provider.DATABRICKS, Mode.TOOLS)
from_deepseek = _gateway_factory(Provider.DEEPSEEK, Mode.TOOLS)
# BEGIN generated gateways
from_zhipuai = _gateway_factory(Provider.ZHIPUAI)
from_zai = _gateway_factory(Provider.ZAI)
from_hubris = _gateway_factory(Provider.HUBRIS)
from_atlascloud = _gateway_factory(Provider.ATLASCLOUD)
from_requesty = _gateway_factory(Provider.REQUESTY)
from_sarvam = _gateway_factory(Provider.SARVAM)
from_orcarouter = _gateway_factory(Provider.ORCAROUTER)
from_minimax = _gateway_factory(Provider.MINIMAX)
from_manifest = _gateway_factory(Provider.MANIFEST)
# END generated gateways
