from __future__ import annotations

from collections import deque
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Callable, Generator, Iterable, Sequence
from contextlib import suppress
from copy import copy
from types import MemberDescriptorType
from typing import TYPE_CHECKING, Any, Generic, cast, get_args, get_origin

from pydantic import BaseModel
from pydantic_core import PydanticUndefined, PydanticUndefinedType
from typing_extensions import Self, TypeVar, Unpack

from instructor._types import Message, RequestOptions, TypeForm, _BudgetOptions, _Extras
from instructor._types import sdk as sdk  # Resolve lazy retry types in get_type_hints().
from instructor.v2.core import openai_endpoints
from instructor.v2.core.hooks import HandlerType, HookNameType, Hooks, _capture_raw
from instructor.v2.core.hooks import HookName as HookName
from instructor.v2.core.mode import RESPONSES_MODES
from instructor.v2.core.protocols import AsyncRetry, Context, Payload, SyncRetry
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.core.utils import is_async, is_model, reject_async_validators
from instructor.v2.dsl._stream import _ownership
from instructor.v2.dsl.partial import Partial, _partials, _snapshot_interval
from instructor.v2.providers.litellm.client import from_litellm as from_litellm
from instructor.v2.providers.openai.client import from_openai as from_openai

_Messages = Sequence[Message]
_Input = str | _Messages | None

if TYPE_CHECKING:
    from collections.abc import Mapping

    class _ResponseInput(_Extras, total=False):
        input: str | Iterable[Mapping[str, object] | BaseModel]

    class _ResponsesOptions(_ResponseInput, RequestOptions): ...
else:
    _ResponseInput = _Extras
    _ResponsesOptions = RequestOptions
T = TypeVar("T", default=Any)
_Model = TypeVar("_Model", bound=BaseModel, default=Any)

_Retries = SyncRetry | AsyncRetry
_Strict = bool | PydanticUndefinedType


class _ResponseBase:
    _native: Callable[..., Any] | None = None

    def __getattr__(self, attr: str) -> Any:
        # Keep retrieve, cancel, compact and future SDK resources available.
        return getattr(object.__getattribute__(self, "client").client.responses, attr)

    def _forward(self, create: Callable[..., T], messages: _Input, model: Any, retries: _Retries, kwargs: Payload) -> T:
        if self._native is not None:
            kwargs["_instructor_responses"] = True
        turns = self._normalize_messages(messages, kwargs)
        return create(messages=turns, response_model=model, max_retries=retries, **kwargs)

    @staticmethod
    def _normalize_messages(messages: _Input, kwargs: Payload) -> _Messages:
        has_input = "input" in kwargs
        if messages is not None and has_input:
            raise TypeError("Pass only one of 'messages' or 'input'")
        continuations = ("prompt", "previous_response_id", "conversation")
        if messages is None and not has_input and not any(map(kwargs.get, continuations)):
            raise TypeError("Either 'messages' or 'input' must be provided")
        turns = kwargs.pop("input", messages if messages is not None else [])
        return [{"role": "user", "content": turns}] if isinstance(turns, str) else turns


class Response(_ResponseBase):
    """Helper for responses API using a patched client."""

    def __init__(self, client: Instructor[Any]):
        self.client = client

    def create(
        self,
        messages: _Input = None,
        response_model: TypeForm[T] | None = None,
        max_retries: SyncRetry = 3,
        context: Context = None,
        strict: _Strict = PydanticUndefined,
        token_budget: int | None = None,
        **kwargs: Unpack[_ResponseInput],
    ) -> T:
        kwargs.update(context=context, strict=strict, token_budget=token_budget)
        return self._forward(self.client.create, messages, response_model, max_retries, kwargs)

    def create_with_completion(
        self,
        messages: _Input = None,
        response_model: TypeForm[T] | None = None,
        max_retries: SyncRetry = 3,
        **kwargs: Unpack[_ResponsesOptions],
    ) -> tuple[T, Any]:
        return self._forward(self.client.create_with_completion, messages, response_model, max_retries, kwargs)

    def create_iterable(
        self,
        messages: _Input = None,
        response_model: TypeForm[T] | None = None,
        max_retries: SyncRetry = 3,
        **kwargs: Unpack[_ResponsesOptions],
    ) -> Generator[T]:
        return self._forward(self.client.create_iterable, messages, response_model, max_retries, kwargs)

    def create_partial(
        self,
        messages: _Input = None,
        response_model: type[_Model] | None = None,
        max_retries: SyncRetry = 3,
        **kwargs: Unpack[_ResponsesOptions],
    ) -> Generator[_Model]:
        return self._forward(self.client.create_partial, messages, response_model, max_retries, kwargs)


class AsyncResponse(_ResponseBase):
    def __init__(self, client: AsyncInstructor):
        self.client = client

    async def create(
        self,
        messages: _Input = None,
        response_model: TypeForm[T] | None = None,
        max_retries: AsyncRetry = 3,
        context: Context = None,
        strict: _Strict = PydanticUndefined,
        token_budget: int | None = None,
        **kwargs: Unpack[_ResponseInput],
    ) -> T:
        kwargs.update(context=context, strict=strict, token_budget=token_budget)
        return await self._forward(self.client.create, messages, response_model, max_retries, kwargs)

    async def create_with_completion(
        self,
        messages: _Input = None,
        response_model: TypeForm[T] | None = None,
        max_retries: AsyncRetry = 3,
        **kwargs: Unpack[_ResponsesOptions],
    ) -> tuple[T, Any]:
        return await self._forward(self.client.create_with_completion, messages, response_model, max_retries, kwargs)

    async def create_iterable(
        self,
        messages: _Input = None,
        response_model: TypeForm[T] | None = None,
        max_retries: AsyncRetry = 3,
        **kwargs: Unpack[_ResponsesOptions],
    ) -> AsyncGenerator[T]:
        return self._forward(self.client.create_iterable, messages, response_model, max_retries, kwargs)

    def create_partial(
        self,
        messages: _Input = None,
        response_model: type[_Model] | None = None,
        max_retries: AsyncRetry = 3,
        **kwargs: Unpack[_ResponsesOptions],
    ) -> AsyncGenerator[_Model]:
        return self._forward(self.client.create_partial, messages, response_model, max_retries, kwargs)


_ResponseT = TypeVar("_ResponseT", bound=_ResponseBase, default=Response)


class Instructor(Generic[_ResponseT]):
    """Wrap a provider call with structured responses, defaults and hooks.

    A request inherits the client's context when its own is None. A dictionary
    replaces the default, including {}. Use context or the deprecated
    validation_context at each scope. Two non-null values conflict.
    """

    default_model: str | None = None
    _openai = False
    _response_type: Callable[..., _ResponseBase] = Response

    def __init__(
        self,
        client: Any | None,
        create: Callable[..., Any],
        mode: Mode = Mode.TOOLS,
        provider: Provider = Provider.OPENAI,
        hooks: Hooks | None = None,
        **kwargs: Unpack[RequestOptions],
    ):
        self.client = client
        self.create_fn = create
        self.mode = mode
        if mode == Mode.FUNCTIONS and not isinstance(self, AsyncInstructor):
            Mode.warn_mode_functions_deprecation()

        if "validation_context" in kwargs:
            from instructor.v2.core.exceptions import RegistryValidationMixin

            kwargs["context"] = RegistryValidationMixin.validate_context_parameters(
                kwargs.get("context"), kwargs.pop("validation_context")
            )
        self.kwargs = kwargs
        self.provider = provider
        self.hooks = hooks or Hooks()

        if mode in RESPONSES_MODES:
            import openai

            assert isinstance(client, (openai.OpenAI, openai.AsyncOpenAI))
            self.responses: _ResponseT = cast(_ResponseT, self._response_type(self))

    @classmethod
    def _from_sdk(
        cls,
        patch: Callable[..., Any],
        client: Any,
        create: Callable[..., Any],
        provider: Provider,
        mode: Mode,
        defaults: Payload,
        **patch_options: Any,
    ) -> Self:
        """Use the same provider and mode for the patch and its client wrapper."""
        if issubclass(cls, AsyncInstructor) and not is_async(create):
            from instructor.v2.providers._clients import as_async

            create = as_async(create)
        patched = patch(func=create, provider=provider, mode=mode, **patch_options)
        wrapper = cls(client=client, create=patched, provider=provider, mode=mode, **defaults)
        wrapper.default_model = patch_options.get("default_model") or defaults.get("model")
        return wrapper

    def on(self, hook_name: HookNameType, handler: HandlerType) -> None:
        self.hooks.on(hook_name, handler)

    def off(self, hook_name: HookNameType, handler: HandlerType) -> None:
        self.hooks.off(hook_name, handler)

    def clear(self, hook_name: HookNameType | None = None) -> None:
        self.hooks.clear(hook_name)

    @property
    def chat(self) -> Self:
        return self

    completions = messages = chat

    def create(
        self,
        response_model: TypeForm[T] | None,
        messages: _Messages,
        max_retries: SyncRetry = 3,
        context: Context = None,
        strict: _Strict = PydanticUndefined,
        hooks: Hooks | None = None,
        token_budget: int | None = None,
        **kwargs: Unpack[_Extras],
    ) -> T:
        if token_budget is not None:
            kwargs["token_budget"] = token_budget
        return self._request(response_model, messages, max_retries, context, strict, hooks, kwargs)

    def create_partial(
        self,
        response_model: type[_Model],
        messages: _Messages,
        max_retries: SyncRetry = 3,
        context: Context = None,
        strict: _Strict = PydanticUndefined,
        hooks: Hooks | None = None,
        *,
        snapshot_interval: int = 1,
        **kwargs: Unpack[_BudgetOptions],
    ) -> Generator[_Model]:
        return self._request(
            response_model, messages, max_retries, context, strict, hooks, kwargs, Partial, snapshot_interval
        )

    def create_iterable(
        self,
        messages: _Messages,
        response_model: TypeForm[T],
        max_retries: SyncRetry = 3,
        context: Context = None,
        strict: _Strict = PydanticUndefined,
        hooks: Hooks | None = None,
        **kwargs: Unpack[_BudgetOptions],
    ) -> Generator[T]:
        return self._request(response_model, messages, max_retries, context, strict, hooks, kwargs, Iterable)

    def create_with_completion(
        self,
        messages: _Messages,
        response_model: TypeForm[T] | None,
        max_retries: SyncRetry = 3,
        context: Context = None,
        strict: _Strict = PydanticUndefined,
        hooks: Hooks | None = None,
        **kwargs: Unpack[_BudgetOptions],
    ) -> tuple[T, Any]:
        hooks, latest = self._capture(response_model, hooks, kwargs)
        response = self._request(response_model, messages, max_retries, context, strict, hooks, kwargs)
        raw = response if response_model is None else getattr(response, "_raw_response", None)
        return response, latest[0] if latest else raw

    def _capture(self, model: Any, hooks: Hooks | None, kwargs: Payload) -> tuple[Hooks | None, deque[Any] | None]:
        # Primitive values and parallel iterators cannot carry _raw_response.
        if model is None or is_model(model):
            return hooks, None
        hooks, latest = _capture_raw(hooks)
        if getattr(self.create_fn, "_instructor_patched_create", False) is True:
            kwargs["_raw_completion"] = latest  # Include cache hits, which do not emit response hooks.
        return hooks, latest

    def _request_model(
        self, model: Any, kwargs: Payload, strict: _Strict, stream: Any, interval: int
    ) -> tuple[Any, _Strict]:
        if getattr(self.create_fn, "_instructor_patched_create", False) is not True:
            reject_async_validators(model)
            strict = strict is not False
        if not stream:
            return model, strict
        kwargs["stream"] = True
        if stream is not Partial:
            return stream[model], strict
        if _snapshot_interval(interval) == 1:
            return _partials.resolve(model), strict
        # Custom cadence belongs to this invocation, never the shared class.
        target = stream[model]
        target.__instructor_snapshot_interval__ = interval
        return target, strict

    def _request(
        self,
        model: Any,
        messages: _Messages,
        retries: _Retries,
        context: Context,
        strict: _Strict,
        hooks: Hooks | None,
        kwargs: Payload,
        stream: Any = None,
        snapshot_interval: int = 1,
    ) -> Any:
        model, strict = self._request_model(model, kwargs, strict, stream, snapshot_interval)
        kwargs = self.handle_kwargs(kwargs)
        if isinstance(strict, bool):
            kwargs["strict"] = strict
        kwargs["messages"] = messages if isinstance(messages, list) else list(messages)
        kwargs["hooks"] = self.hooks if hooks is None else self.hooks + hooks
        if context is None and kwargs.get("validation_context") is None:
            context = kwargs.get("context")
        kwargs.update(response_model=model, max_retries=retries, context=context)
        send = self._openai_endpoint(kwargs) if self._openai else self.create_fn
        return send(**kwargs)

    def _openai_endpoint(self, kwargs: Payload) -> Callable[..., Any]:
        explicit = kwargs.pop("_instructor_responses", False)
        if not explicit and (
            self.mode is not Mode.TOOLS
            or kwargs["response_model"] is None
            or not openai_endpoints.prefer_responses(kwargs.get("model", self.default_model), self.client)
        ):
            return self.create_fn
        if not explicit:
            kwargs.setdefault("store", False)
        return self.responses._native or self.create_fn

    def handle_kwargs(self, kwargs: Payload) -> Payload:
        """Apply client defaults without overriding request options."""
        for key, value in self.kwargs.items():
            kwargs.setdefault(key, value)
        return kwargs

    def __copy__(self) -> Self:
        copied = object.__new__(type(self))
        copied.__dict__.update(self.__dict__)
        slotted = (cls for cls in type(self).__mro__ if vars(cls).get("__slots__"))
        for cls in slotted:
            for slot in (d for d in vars(cls).values() if isinstance(d, MemberDescriptorType)):
                with suppress(AttributeError):  # Leave unassigned slots untouched.
                    slot.__set__(copied, slot.__get__(self, type(self)))
        # Do not invoke __getattr__ and accidentally load an SDK endpoint.
        try:
            responses = object.__getattribute__(self, "responses")
        except AttributeError:
            return copied
        if isinstance(responses, (Response, AsyncResponse)) and responses.client is self:
            copied.responses = copy(responses)
            copied.responses.client = copied
        return copied

    def __getattr__(self, attr: str) -> Any:
        if attr in {"create", "chat", "messages"}:
            return object.__getattribute__(self, attr)
        if attr == "responses" and self._openai:
            from instructor.v2.providers.openai.client import _structured_responses

            self.responses = _structured_responses(self)
            return self.responses
        return getattr(object.__getattribute__(self, "client"), attr)


class AsyncInstructor(Instructor[AsyncResponse]):
    """Async client wrapper that adds structured output support."""

    _response_type = AsyncResponse

    async def create(  # type: ignore[override]  # ty: ignore[invalid-method-override]
        self,
        response_model: TypeForm[T] | None,
        messages: _Messages,
        max_retries: AsyncRetry = 3,
        context: Context = None,
        strict: _Strict = PydanticUndefined,
        hooks: Hooks | None = None,
        token_budget: int | None = None,
        **kwargs: Unpack[_Extras],
    ) -> T:
        if token_budget is not None:
            kwargs["token_budget"] = token_budget
        origin = get_origin(response_model)
        streaming = origin in (AsyncIterable, AsyncIterator, AsyncGenerator) or (
            origin is Iterable and self.mode not in Mode.parallel_modes()
        )
        if streaming and (items := get_args(response_model)):
            reject_async_validators(response_model)
            stream = self.create_iterable(messages, items[0], max_retries, context, strict, hooks, **kwargs)
            return cast(T, stream)
        return await self._request(response_model, messages, max_retries, context, strict, hooks, kwargs)

    async def create_partial(  # type: ignore[override]  # ty: ignore[invalid-method-override]
        self,
        response_model: type[_Model],
        messages: _Messages,
        max_retries: AsyncRetry = 3,
        context: Context = None,
        strict: _Strict = PydanticUndefined,
        hooks: Hooks | None = None,
        *,
        snapshot_interval: int = 1,
        **kwargs: Unpack[_BudgetOptions],
    ) -> AsyncGenerator[_Model]:
        response = await self._request(
            response_model, messages, max_retries, context, strict, hooks, kwargs, Partial, snapshot_interval
        )
        async with _ownership(response):
            async for item in response:
                yield item

    async def create_iterable(  # type: ignore[override]  # ty: ignore[invalid-method-override]
        self,
        messages: _Messages,
        response_model: TypeForm[T],
        max_retries: AsyncRetry = 3,
        context: Context = None,
        strict: _Strict = PydanticUndefined,
        hooks: Hooks | None = None,
        **kwargs: Unpack[_BudgetOptions],
    ) -> AsyncGenerator[T]:
        response = await self._request(response_model, messages, max_retries, context, strict, hooks, kwargs, Iterable)
        async with _ownership(response):
            async for item in response:
                yield item

    async def create_with_completion(  # type: ignore[override]  # ty: ignore[invalid-method-override]
        self,
        messages: _Messages,
        response_model: TypeForm[T] | None,
        max_retries: AsyncRetry = 3,
        context: Context = None,
        strict: _Strict = PydanticUndefined,
        hooks: Hooks | None = None,
        **kwargs: Unpack[_BudgetOptions],
    ) -> tuple[T, Any]:
        hooks, latest = self._capture(response_model, hooks, kwargs)
        response = await self._request(response_model, messages, max_retries, context, strict, hooks, kwargs)
        raw = response if response_model is None else getattr(response, "_raw_response", None)
        return response, latest[0] if latest else raw
