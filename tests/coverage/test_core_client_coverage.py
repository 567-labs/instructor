from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Iterable
from contextlib import suppress
from copy import copy
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import openai
import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel, PrivateAttr

from instructor.v2.core import client as core_client
from instructor.v2.core.client import AsyncInstructor, AsyncResponse, Instructor, Response
from instructor.v2.core.hooks import HookName, Hooks
from instructor.v2.core.mode import Mode
from tests import openai_http as httpx
from tests._models import turn
from tests.coverage._streams import async_items, collect_items, mock_call, resolve, stream_source


class User(BaseModel):
    name: str
    _raw_response: Any = PrivateAttr(default=None)


MESSAGES = turn("Return a user")
CLIENTS = {False: (Instructor, Response, openai.OpenAI), True: (AsyncInstructor, AsyncResponse, openai.AsyncOpenAI)}


@given(st.text(max_size=35), st.booleans())
async def test_responses_endpoint_and_input_alias_match_the_client(asynchronous, text, alias):
    """b7b919fd. Each access path uses the right sync or async endpoint and returns its raw reply."""
    send = mock_call(asynchronous)
    _, facade, sdk_type = CLIENTS[asynchronous]
    sdk: Any = Mock(spec=sdk_type, chat=Mock(), responses=Mock(create=send))
    endpoint = core_client.from_openai(sdk, Mode.RESPONSES_TOOLS).responses
    assert type(endpoint) is facade
    inputs: dict[str, Any] = {"input": text} if alias else {"messages": turn(text)}
    result = await resolve(endpoint.create(response_model=None, temperature=0, **inputs), asynchronous)
    assert result is send.return_value
    send.assert_called_once_with(input=turn(text or []), temperature=0)
    sdk.chat.completions.create.assert_not_called()
    assert endpoint._normalize_messages(MESSAGES, {}) is MESSAGES
    with pytest.raises(TypeError, match="Either 'messages' or 'input'"):
        endpoint._normalize_messages(None, {})
    with pytest.raises(TypeError, match="Pass only one of 'messages' or 'input'"):
        endpoint._normalize_messages(MESSAGES, {"input": text})


@pytest.mark.parametrize("client_class", [Instructor, AsyncInstructor])
@pytest.mark.parametrize("underlying", [None, object()])
def test_shallow_copy_preserves_client_state(client_class, underlying):
    client = client_class(client=underlying, create=Mock(), model="default-model")
    copied = copy(client)
    assert copied is not client and type(copied) is client_class
    assert copied.client is underlying and copied.create_fn is client.create_fn
    assert copied.kwargs is client.kwargs and copied.hooks is client.hooks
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
    cls, facade, _ = CLIENTS[asynchronous]
    if slotted:
        cls = type("Slotted", (cls,), {"__slots__": ("responses",)})
    async with httpx.connected(
        "https://openai.invalid", asynchronous, lambda _: pytest.fail("unexpected I/O")
    ) as native:
        client = cls(native, mock_call(asynchronous, return_value=User(name="Original")), mode=mode, model="Original")
        copied = copy(client)
        copied.create_fn = mock_call(asynchronous, return_value=User(name="Copied"))
        copied.kwargs = {"model": "Copied"}
        copied.hooks = Hooks()
        assert copied.responses is not client.responses
        for owner, name in ((copied, "Copied"), (client, "Original")):
            assert owner.client is native
            assert isinstance(owner.responses, facade)
            assert owner.responses.client is owner
            result = await resolve(owner.responses.create(input="Return a user", response_model=User), asynchronous)
            assert result == User(name=name)
            assert isinstance(owner.create_fn, Mock)
            assert owner.create_fn.call_args.kwargs["model"] == name
            assert owner.create_fn.call_args.kwargs["hooks"] is owner.hooks
        # An explicitly borrowed frontend must stay attached to its actual owner.
        cast(Any, copied).responses = client.responses
        assert copy(copied).responses is client.responses


async def test_unpatched_create_captures_primitives_without_private_options(asynchronous):
    raw = object()

    def send(**options):
        assert "_raw_completion" not in options
        options["hooks"].emit_completion_response(raw)
        return 7

    cls, _, _ = CLIENTS[asynchronous]
    client = cls(None, mock_call(asynchronous, side_effect=send))
    assert await resolve(client.create_with_completion(MESSAGES, int), asynchronous) == (7, raw)


@pytest.mark.parametrize("responses", [False, True])
async def test_client_methods_preserve_defaults_hooks_and_stream_protocol(monkeypatch, asynchronous, responses):
    events = []
    hooks, local = Hooks(), Hooks()
    hooks.on(HookName.COMPLETION_RESPONSE, lambda _: events.append("client"))
    local.on(HookName.COMPLETION_RESPONSE, lambda _: events.append("call"))
    complete = User(name="Ada")
    complete._raw_response = object()
    tasks = [complete, User(name="Grace")]
    snapshots = [User.model_construct(name=None), complete]

    replies = [complete, complete, stream_source(tasks, asynchronous), stream_source(snapshots, asynchronous)]
    create = mock_call(asynchronous, side_effect=replies)
    cls, facade, _ = CLIENTS[asynchronous]
    warnings = Mock()
    monkeypatch.setattr(Mode, "warn_mode_functions_deprecation", warnings)
    sdk = Mock(account="local")
    default = {"request": 0}
    client = cls(
        sdk, create, Mode.FUNCTIONS, hooks=hooks, model="default", temperature=0.1, max_retries=9, context=default
    )
    assert warnings.call_count == int(not asynchronous)
    assert client.chat.completions.messages is client
    assert client.account == "local"
    assert client.__getattr__("create").__self__ is client
    target: Any = facade(client) if responses else client
    context = {"request": 1}

    def options(text, attempts):
        turns = {"input": text} if responses else {"messages": MESSAGES, "hooks": local}
        return {**turns, "response_model": User, "max_retries": attempts}

    request = target.create(**options("one", 1), strict=False, context=context, temperature=0, model="override")
    assert await resolve(request, asynchronous) is complete
    parsed, raw = await resolve(target.create_with_completion(**options("raw", 2)), asynchronous)
    assert parsed is complete
    assert raw is complete._raw_response
    # Only the async Responses facade requires awaiting create_iterable first.
    rows = await resolve(target.create_iterable(**options("list", 3), context={}), responses and asynchronous)
    assert await collect_items(rows, asynchronous) == tasks
    partials = target.create_partial(**options("partial", 4), strict=False)
    assert await collect_items(partials, asynchronous) == snapshots

    calls = [call.kwargs for call in create.call_args_list]
    assert [c["max_retries"] for c in calls] == [1, 2, 3, 4]
    assert calls[0]["strict"] is calls[3]["strict"] is False
    assert calls[0]["response_model"] is User
    assert calls[0]["context"] is context
    assert calls[1]["context"] is calls[3]["context"] is default
    assert calls[2]["context"] == {}
    assert not any(c.get("stream") for c in calls[:2])
    assert calls[2]["stream"] is calls[3]["stream"] is True
    assert calls[3]["response_model"]._original_model is User
    assert calls[2]["response_model"] == Iterable[User]
    assert [(c["model"], c["temperature"]) for c in calls] == [("override", 0)] + [("default", 0.1)] * 3
    if responses:
        assert [c["messages"] for c in calls] == [turn(text) for text in ("one", "raw", "list", "partial")]
        assert all(c["hooks"] is hooks for c in calls)
        return
    for call in calls:
        assert call["messages"] is MESSAGES
        events.clear()
        call["hooks"].emit_completion_response(object())
        assert events == ["client", "call"]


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
            st.sampled_from([*HookName, *(event.value for event in HookName)]),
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
    for key, action, i in steps:
        event = HookName(key)
        match action:
            case "on":
                client.on(key, callbacks[i])
                expected[event].append(i)
            case "off":
                client.off(key, callbacks[i])
                with suppress(ValueError):
                    expected[event].remove(i)
            case "clear":
                client.clear(key)
                expected[event].clear()
            case _:
                client.clear()
                expected = {event: [] for event in HookName}
        for name, indices in expected.items():
            assert (name in client.hooks._handlers) == bool(indices)
            seen.clear()
            client.hooks.emit(name)
            assert seen == indices


def test_legacy_factories_share_all_signatures_and_modes():
    import instructor
    import instructor.core as legacy

    assert legacy.__getattr__("client").Instructor is legacy.Instructor is Instructor
    assert legacy.__getattr__("retry").retry_async is legacy.retry_async
    assert legacy.from_openai is core_client.from_openai is instructor.from_openai
    assert legacy.from_litellm is core_client.from_litellm is instructor.from_litellm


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
