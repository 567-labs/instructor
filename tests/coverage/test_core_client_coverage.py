from __future__ import annotations

import inspect
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Iterable
from copy import copy
from typing import Any, cast, get_origin
from unittest.mock import AsyncMock, Mock

import openai
import pytest
from hypothesis import given, strategies as st
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, PrivateAttr
from typing_extensions import get_overloads

from instructor.v2.core import client as core_client
from instructor.v2.core.client import AsyncInstructor, AsyncResponse, Instructor, Response
from instructor.v2.core.hooks import HookName, Hooks
from instructor.v2.core.mode import Mode
from tests import openai_http as httpx
from tests.coverage._streams import async_items, collect_items, resolve


class User(BaseModel):
    name: str
    _raw_response: Any = PrivateAttr(default=None)


MESSAGES: list[ChatCompletionMessageParam] = [{"role": "user", "content": "Return a user"}]


def hooks_with_handler(label: str, events: list[str]) -> Hooks:
    hooks = Hooks()
    hooks.on(HookName.COMPLETION_RESPONSE, lambda _response: events.append(label))
    return hooks


def assert_combined_hooks(hooks: Hooks, events: list[str]) -> None:
    hooks.emit_completion_response(object())
    assert events[-2:] == ["client", "call"]


@given(st.text(max_size=35), st.booleans())
async def test_responses_endpoint_and_input_alias_match_the_client(asynchronous, text, alias):
    """b7b919fd. Each access path uses the right sync or async endpoint and returns its raw reply."""
    send = AsyncMock() if asynchronous else Mock()
    sdk: Any = Mock(
        spec=openai.AsyncOpenAI if asynchronous else openai.OpenAI, chat=Mock(), responses=Mock(create=send)
    )
    endpoint = core_client.from_openai(sdk, Mode.RESPONSES_TOOLS).responses
    assert type(endpoint) is (AsyncResponse if asynchronous else Response)
    turns = [{"role": "user", "content": text}]
    inputs: dict[str, Any] = {"input": text} if alias else {"messages": turns}
    result = await resolve(endpoint.create(response_model=None, temperature=0, **inputs), asynchronous)
    assert result is send.return_value
    send.assert_called_once_with(input=[{"role": "user", "content": text or []}], temperature=0)
    sdk.chat.completions.create.assert_not_called()
    assert endpoint._normalize_messages(MESSAGES, {}) is MESSAGES
    with pytest.raises(TypeError, match="Either 'messages' or 'input'"):
        endpoint._normalize_messages(None, {})
    with pytest.raises(TypeError, match="Pass only one of 'messages' or 'input'"):
        endpoint._normalize_messages(MESSAGES, {"input": text})


@pytest.mark.parametrize("client_class", [Instructor, AsyncInstructor])
@pytest.mark.parametrize("underlying", [None, object()])
def test_shallow_copy_preserves_client_state(client_class: type[Instructor], underlying: Any) -> None:
    def create(**_kwargs: Any) -> User:
        return User(name="Ada")

    client = client_class(client=underlying, create=create, model="default-model")

    copied = copy(client)

    assert copied is not client
    assert type(copied) is client_class
    assert copied.client is underlying
    assert copied.create_fn is create
    assert copied.kwargs is client.kwargs
    assert copied.hooks is client.hooks
    assert copied.chat.completions.messages is copied
    with pytest.raises(AttributeError):
        _ = copied.missing_attribute


@pytest.mark.parametrize("client_class", [Instructor, AsyncInstructor])
def test_shallow_copy_preserves_inherited_and_private_slots(client_class: type[Instructor]) -> None:
    slotted_base = type("SlottedBase", (client_class,), {"__slots__": ("inherited_state",)})
    slotted_client = type(
        "SlottedClient", (slotted_base,), {"__slots__": ("custom_state", "__private_state", "unset_state")}
    )
    client = slotted_client(client=None, create=lambda **kwargs: kwargs)
    client.inherited_state = object()
    client.custom_state = object()
    client._SlottedClient__private_state = object()

    copied = copy(client)

    assert type(copied) is slotted_client
    assert copied.inherited_state is client.inherited_state
    assert copied.custom_state is client.custom_state
    assert copied._SlottedClient__private_state is client._SlottedClient__private_state
    assert not hasattr(copied, "unset_state")


@pytest.mark.parametrize("mode", [Mode.RESPONSES_TOOLS, Mode.RESPONSES_TOOLS_WITH_INBUILT_TOOLS])
@pytest.mark.parametrize("slotted", [False, True])
async def test_shallow_copy_rebinds_responses(mode, slotted, asynchronous):
    cls = AsyncInstructor if asynchronous else Instructor
    if slotted:
        cls = type("Slotted", (cls,), {"__slots__": ("responses",)})
    transport = httpx.MockTransport(lambda _: pytest.fail("unexpected network call"))
    native = (
        openai.AsyncOpenAI(api_key="offline", http_client=httpx.AsyncClient(transport=transport))
        if asynchronous
        else openai.OpenAI(api_key="offline", http_client=httpx.Client(transport=transport))
    )
    try:
        mock = AsyncMock if asynchronous else Mock
        client = cls(native, mock(return_value=User(name="Original")), mode=mode, model="Original")
        copied = copy(client)
        copied.create_fn = mock(return_value=User(name="Copied"))
        copied.kwargs = {"model": "Copied"}
        copied.hooks = Hooks()
        assert copied.responses is not client.responses
        for owner, name in ((copied, "Copied"), (client, "Original")):
            assert owner.client is native
            assert isinstance(owner.responses, AsyncResponse if asynchronous else Response)
            assert owner.responses.client is owner
            result = await resolve(owner.responses.create(input="Return a user", response_model=User), asynchronous)
            assert result == User(name=name)
            assert isinstance(owner.create_fn, Mock)
            assert owner.create_fn.call_args.kwargs["model"] == name
            assert owner.create_fn.call_args.kwargs["hooks"] is owner.hooks
        # An explicitly borrowed frontend must stay attached to its actual owner.
        cast(Any, copied).responses = client.responses
        assert copy(copied).responses is client.responses
    finally:
        await resolve(native.close(), asynchronous)


@pytest.mark.parametrize("responses", [False, True])
async def test_client_methods_preserve_defaults_hooks_and_stream_protocol(monkeypatch, asynchronous, responses):
    events = []
    hooks = hooks_with_handler("client", events)
    local = hooks_with_handler("call", events)
    complete = User(name="Ada")
    complete._raw_response = object()
    tasks = [complete, User(name="Grace")]
    snapshots = [User.model_construct(name=None), complete]

    def reply(**request):
        if not request.get("stream"):
            return complete
        items = tasks if get_origin(request["response_model"]) is Iterable else snapshots
        return async_items(items) if asynchronous else iter(items)

    create = (AsyncMock if asynchronous else Mock)(side_effect=reply)
    cls = AsyncInstructor if asynchronous else Instructor
    warnings = Mock()
    monkeypatch.setattr(Mode, "warn_mode_functions_deprecation", warnings)
    sdk = Mock(account="local")
    client = cls(sdk, create, Mode.FUNCTIONS, hooks=hooks, model="default", temperature=0.1, max_retries=9)
    assert warnings.call_count == int(not asynchronous)
    assert client.chat.completions.messages is client and client.account == "local"
    assert client.__getattr__("create").__self__ is client
    target: Any = client
    if responses:
        target = AsyncResponse(client) if isinstance(client, AsyncInstructor) else Response(client)
    context = {"request": 1}

    def options(text, attempts):
        turns = {"input": text} if responses else {"messages": MESSAGES, "hooks": local}
        return {**turns, "response_model": User, "max_retries": attempts}

    request = target.create(**options("one", 1), strict=False, context=context, temperature=0, model="override")
    assert await resolve(request, asynchronous) is complete
    parsed, raw = await resolve(target.create_with_completion(**options("raw", 2)), asynchronous)
    assert parsed is complete and raw is complete._raw_response
    # Only the async Responses facade requires awaiting create_iterable first.
    rows = await resolve(target.create_iterable(**options("list", 3)), responses and asynchronous)
    assert await collect_items(rows, asynchronous) == tasks
    partials = target.create_partial(**options("partial", 4), strict=False)
    assert await collect_items(partials, asynchronous) == snapshots

    calls = [call.kwargs for call in create.call_args_list]
    assert [c["max_retries"] for c in calls] == [1, 2, 3, 4]
    assert calls[0]["strict"] is calls[3]["strict"] is False
    assert calls[0]["response_model"] is User and calls[0]["context"] is context
    assert calls[2]["stream"] is calls[3]["stream"] is True
    assert calls[3]["response_model"]._original_model is User
    assert calls[2]["response_model"] == Iterable[User]
    for text, call in zip(("one", "raw", "list", "partial"), calls, strict=True):
        assert call["model"] == ("override" if text == "one" else "default")
        assert call["temperature"] == (0 if text == "one" else 0.1)
        if responses:
            assert call["messages"] == [{"role": "user", "content": text}]
            assert call["hooks"] is hooks
        else:
            assert call["messages"] is MESSAGES
            assert_combined_hooks(call["hooks"], events)


@pytest.mark.parametrize("hint", [Iterable[User], AsyncIterable[User], AsyncIterator[User], AsyncGenerator[User, None]])
@given(names=st.lists(st.text(max_size=25), max_size=5))
async def test_async_iterable_annotation_implies_a_stream(hint, names):
    """fd391e1e, 694414e9. Awaiting create returns one lazy stream, in input order."""
    tasks = [User(name=name) for name in names]
    create = AsyncMock(return_value=async_items(tasks))
    client = AsyncInstructor(None, create)
    rows = await client.create(hint, MESSAGES)
    create.assert_not_called()
    assert await collect_items(rows, True) == tasks
    assert create.call_args.kwargs["stream"] is True
    assert create.call_args.kwargs["response_model"] == Iterable[User]


@given(
    st.lists(
        st.tuples(
            st.sampled_from(HookName),
            st.booleans(),
            st.sampled_from(["on", "off", "clear", "reset"]),
            st.integers(0, 2),
        )
    )
)
def test_client_hooks_follow_an_ordered_multiset(steps):
    """9ef3ebd4. String and enum names address the same event. Removal consumes one registration."""
    client = Instructor(None, lambda **_: None)
    expected = {event: [] for event in HookName}
    seen = []
    callbacks = [lambda i=i: seen.append(i) for i in range(3)]
    for event, as_text, action, i in steps:
        key = event.value if as_text else event
        if action == "on":
            client.on(key, callbacks[i])
            expected[event].append(i)
        elif action == "off":
            client.off(key, callbacks[i])
            if i in expected[event]:
                expected[event].remove(i)
        elif action == "clear":
            client.clear(key)
            expected[event].clear()
        else:
            client.clear()
            expected = {event: [] for event in HookName}
        for key, indices in expected.items():
            assert (key in client.hooks._handlers) == bool(indices)
            seen.clear()
            client.hooks.emit(key)
            assert seen == indices


def test_compat_openai_forwarding_keeps_both_overloads(monkeypatch):
    import instructor.core as legacy

    assert legacy.__getattr__("client").Instructor is legacy.Instructor is Instructor
    assert legacy.__getattr__("retry").retry_async is legacy.retry_async
    assert legacy.from_openai is core_client.from_openai
    wrap = Mock()
    client = cast(openai.OpenAI, object())
    monkeypatch.setattr("instructor.v2.providers.openai.client.from_openai", wrap)
    assert core_client.from_openai(client, Mode.JSON, model="local") is wrap.return_value
    wrap.assert_called_once_with(client=client, mode=Mode.JSON, model="local")
    parameters = [tuple(inspect.signature(o).parameters) for o in get_overloads(core_client.from_openai)]
    assert parameters == [("client", "mode", "kwargs")] * 2


@pytest.mark.parametrize("flag", [True, False, None])
def test_compat_litellm_forwarding_preserves_omitted_flag(monkeypatch, flag):
    wrap = Mock()
    monkeypatch.setattr("instructor.v2.providers.litellm.client.from_litellm", wrap)
    completion = AsyncMock() if flag else Mock()
    options = {} if flag is None else {"async_client": flag}
    assert core_client.from_litellm(completion, Mode.JSON, model="local", **options) is wrap.return_value
    wrap.assert_called_once_with(completion=completion, mode=Mode.JSON, model="local", **options)


async def test_async_stream_ownership_accepts_iterators_without_aclose():
    class Events:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

    async def create(**kwargs):
        assert kwargs["stream"]
        return Events()

    client = AsyncInstructor(client=None, create=create)
    assert [item async for item in client.create_iterable([], User)] == []


async def test_async_unparameterized_iterable_fails_before_provider_io():
    import typing

    from instructor.v2.core.patch import patch

    async def create(**_kwargs):
        pytest.fail("expected a model error before provider invocation")

    client = AsyncInstructor(client=None, create=patch(create=create))
    with pytest.raises(ValueError, match="parameterized"):
        await client.create(cast(Any, typing.Iterable), [])
