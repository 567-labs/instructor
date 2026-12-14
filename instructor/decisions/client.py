"""HTTP clients for decision endpoints."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from functools import partial
from importlib.util import find_spec
from types import ModuleType
from typing import TYPE_CHECKING, Any, Generic, Literal, Protocol, TypeVar, cast

from pydantic import BaseModel
from pydantic_core import PydanticUndefined, PydanticUndefinedType
from typing_extensions import Self, TypedDict, Unpack

from instructor._optional import require
from instructor.models import _OPENAI_MODEL
from instructor.v2.core.protocols import Context, Payload

from .openai import DecisionInput, answer_envelope, request_body
from .schema import _Field, _prepare, parse_answers

if TYPE_CHECKING:
    import openai


# Either HTTPX distribution may be absent. Match the operations we use statically
# and check the concrete client against the installed SDK at construction.
class _SyncHTTP(Protocol):
    def post(self, url: str, *, json: Payload, headers: dict[str, str], timeout: Any) -> Any: ...
    def close(self) -> None: ...


class _AsyncHTTP(Protocol):
    async def post(self, url: str, *, json: Payload, headers: dict[str, str], timeout: Any) -> Any: ...
    async def aclose(self) -> None: ...


T = TypeVar("T", bound=BaseModel)
_ENDPOINTS = {
    "openai": ("https://api.openai.com/v1/decisions", "OPENAI_API_KEY"),
    "typesafe": ("https://api.typesafe.ai/v1/systemone", "TYPESAFE_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/alpha/decisions", "OPENROUTER_API_KEY"),
}


_Timeout = float | None | PydanticUndefinedType
_HTTP = TypeVar("_HTTP", bound="_SyncHTTP | _AsyncHTTP")
_SDK = TypeVar("_SDK", bound="openai.OpenAI | openai.AsyncOpenAI")


class _FactoryOptions(TypedDict, total=False):
    api_key: str | None
    endpoint: str | None
    timeout: _Timeout


class _PromptCache(TypedDict, total=False):
    mode: Literal["implicit", "explicit"]
    ttl: Literal["30m"]


class _OpenAIOptions(TypedDict, total=False):
    prompt_cache_key: str
    prompt_cache_options: _PromptCache
    safety_identifier: str


class _Options(_OpenAIOptions, total=False, closed=True):
    context: Context
    input: DecisionInput | None
    strict: bool


def _transport(client: object) -> ModuleType:
    # Borrow an SDK's existing HTTPX generation without installing another.
    http2 = sys.modules.get("httpx2")
    if http2 and isinstance(client, (http2.Client, http2.AsyncClient)):
        return http2
    module = "httpx2" if find_spec("httpx") is None and find_spec("httpx2") else "httpx"
    return require(module, "decisions")


class _Client(Generic[_HTTP, _SDK]):
    _async = False

    def __init__(
        self,
        model: str,
        endpoint: str,
        api_key: str | None,
        http_client: _HTTP | None = None,
        timeout: _Timeout = PydanticUndefined,
        *,
        provider: str = "typesafe",
        _sdk_client: _SDK | None = None,
    ) -> None:
        self.model, self.endpoint = model, endpoint
        self._provider, self._api_key = provider, api_key
        self._sdk = _sdk_client
        if _sdk_client is not None:
            self._owned = False
            self._client: _HTTP | _SDK = _sdk_client
            return
        http = _transport(http_client)
        factory = http.AsyncClient if self._async else http.Client
        if http_client is not None and not isinstance(http_client, factory):
            raise TypeError(f"decisions require an {http.__name__}.{factory.__name__}")
        self._timeout, timeout = (http.USE_CLIENT_DEFAULT, 60.0) if timeout is PydanticUndefined else (timeout, timeout)
        self._owned = http_client is None
        self._client = http_client if http_client is not None else factory(timeout=timeout)

    def _post(self, body: Payload) -> Any:
        if self._sdk is None:
            return cast(_HTTP, self._client).post(
                self.endpoint, json=body, timeout=self._timeout, headers={"Authorization": f"Bearer {self._api_key}"}
            )
        resource = getattr(self._sdk, "decisions", None)
        if resource is not None:
            return resource.with_raw_response.create(**body)
        # OpenAI SDKs that predate the decisions resource can post this route.
        return self._sdk.post("/decisions", cast_to=object, body=body)

    def _parse(
        self, model: type[T], fields: list[_Field], state: Payload, strict: bool, openai: bool, response: Any
    ) -> tuple[T, Payload]:
        if self._sdk is None:
            response.raise_for_status()
            raw = response.json()
        else:
            raw = response.http_response.json() if hasattr(response, "http_response") else response
        answers = answer_envelope(fields, raw) if openai else raw
        return parse_answers(model, fields, answers, state, strict), raw

    def _submit(
        self,
        model: type[T],
        *,
        context: Context = None,
        input: DecisionInput | None = None,
        strict: bool = True,
        **options: Unpack[_OpenAIOptions],
    ) -> tuple[Any, Callable[[Any], tuple[T, Payload]]]:
        openai = self._provider == "openai"
        unknown = next((key for key in options if key not in _OpenAIOptions.__optional_keys__), None)
        if unknown is not None:
            raise TypeError(f"Decisions got an unexpected keyword argument {unknown!r}")
        if (input is not None or options) and not openai:
            raise TypeError(
                "input and cache or safety options are supported only for OpenAI Decisions. Use context for Jev."
            )
        state, fields = _prepare(model, context, has_input=input is not None)
        if openai:
            body = request_body(self.model, fields, state, input)
            body.update(options)
        else:
            body = {"model": self.model, "state": state, "questions": {f.name: f.question for f in fields}}

        return self._post(body), partial(self._parse, model, fields, state, strict, openai)


class DecisionsClient(_Client["_SyncHTTP", "openai.OpenAI"]):
    """Synchronous decision client. A supplied transport remains caller-owned."""

    class _Config(_FactoryOptions, total=False, closed=True):
        http_client: _SyncHTTP | None

    def create(self, *, response_model: type[T], **options: Unpack[_Options]) -> T:
        return self.create_with_completion(response_model=response_model, **options)[0]

    def create_with_completion(self, *, response_model: type[T], **options: Unpack[_Options]) -> tuple[T, Payload]:
        response, parse = self._submit(response_model, **options)
        return parse(response)

    def close(self) -> None:
        if self._owned:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class AsyncDecisionsClient(_Client["_AsyncHTTP", "openai.AsyncOpenAI"]):
    """Async decision client. A supplied transport remains caller-owned."""

    class _Config(_FactoryOptions, total=False, closed=True):
        http_client: _AsyncHTTP | None

    _async = True

    async def create(self, *, response_model: type[T], **options: Unpack[_Options]) -> T:
        return (await self.create_with_completion(response_model=response_model, **options))[0]

    async def create_with_completion(
        self, *, response_model: type[T], **options: Unpack[_Options]
    ) -> tuple[T, Payload]:
        response, parse = self._submit(response_model, **options)
        return parse(await response)

    async def close(self) -> None:
        if self._owned:
            await cast("_AsyncHTTP", self._client).aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()


def from_openai_decisions(
    client: openai.OpenAI | openai.AsyncOpenAI, model: str | None, *, timeout: _Timeout = PydanticUndefined
) -> DecisionsClient | AsyncDecisionsClient:
    import openai

    options: Payload = {"max_retries": 0}
    if timeout is not PydanticUndefined:
        options["timeout"] = timeout
    model = model or _OPENAI_MODEL
    endpoint = str(client.base_url.join("decisions"))
    sdk = client.with_options(**options)
    if isinstance(sdk, openai.AsyncOpenAI):
        return AsyncDecisionsClient(model, endpoint, None, provider="openai", _sdk_client=sdk)
    return DecisionsClient(model, endpoint, None, provider="openai", _sdk_client=sdk)


def from_decisions_provider(
    provider: str,
    model: str,
    *,
    async_client: bool,
    api_key: str | None,
    endpoint: str | None = None,
    http_client: _SyncHTTP | _AsyncHTTP | None = None,
    timeout: _Timeout = PydanticUndefined,
) -> DecisionsClient | AsyncDecisionsClient:
    if provider not in _ENDPOINTS:
        raise ValueError(f"Decisions mode does not support provider {provider!r}")
    default_endpoint, key_name = _ENDPOINTS[provider]
    api_key = api_key or os.environ.get(key_name)
    if not api_key:
        raise ValueError(f"Set {key_name} or pass api_key to use decisions mode")
    endpoint = default_endpoint if endpoint is None else endpoint
    # The shared constructor checks that a borrowed client has the correct kind.
    cls = AsyncDecisionsClient if async_client else DecisionsClient
    return cls(model, endpoint, api_key, cast(Any, http_client), timeout, provider=provider)
