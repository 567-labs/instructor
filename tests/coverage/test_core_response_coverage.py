from __future__ import annotations

import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel, ValidationError
from typing_extensions import TypedDict

import instructor.v2.core.response as response_module
from instructor.dsl.iterable import IterableBase
from instructor.dsl.response_list import ListResponse
from instructor.mode import Mode
from instructor.processing.response import process_response, process_response_async
from instructor.utils.core import prepare_response_model
from instructor.v2.core.providers import Provider
from instructor.v2.core.registry import ModeRegistry
from instructor.v2.core.response import handle_response_model, is_typed_dict
from instructor.v2.dsl.iterable import IterableModel
from instructor.v2.dsl.parallel import ParallelBase
from instructor.v2.dsl.partial import Partial
from instructor.v2.dsl.simple_type import AdapterBase
from tests._models import User, turn
from tests.coverage._openai import chat_completion, tool_call, tool_chunks
from tests.coverage._streams import async_items, collect_items, resolve, stream_source


class UsersEnvelope(BaseModel, IterableBase):
    tasks: list[User]

    @classmethod
    def from_response(
        cls, response: Any, *, validation_context: dict[str, Any] | None = None, strict: bool | None = None, mode: Mode
    ) -> UsersEnvelope:
        assert mode is Mode.JSON
        return cls.model_validate_json(response.content[0].text, context=validation_context, strict=strict)


class IntegerAdapter(AdapterBase):
    content: int


def _install_parser(monkeypatch: pytest.MonkeyPatch, parser: Callable[..., Any]) -> None:
    registry = ModeRegistry()

    original = response_module.mode_registry.get_handlers(Provider.OPENAI, Mode.JSON)
    registry.register(Provider.UNKNOWN, Mode.JSON, original.request_handler, original.reask_handler, parser)
    monkeypatch.setattr(response_module, "mode_registry", registry)


USERS = [User(name="Ada", age=36), User(name="Lin", age=29)]
TASKS = {"tasks": [user.model_dump() for user in USERS]}


@pytest.fixture
def parse(asynchronous):
    process = process_response_async if asynchronous else process_response

    async def read(raw, model=None, *, stream=False, **options):
        result = process(raw, response_model=model, stream=stream, **options)
        return await resolve(result, asynchronous)

    return read


async def test_raw_valid_and_invalid_tool_results(parse):
    raw = chat_completion(tool_calls=[tool_call("User", USERS[0].model_dump())])
    assert await parse(raw) is raw
    result = await parse(raw, User)
    assert result == USERS[0] and result._raw_response is raw
    with pytest.raises(KeyError, match="not registered"):
        await parse(raw, User, mode=Mode.JSON, provider=Provider.UNKNOWN)
    with pytest.raises(ValidationError, match="age"):
        await parse(chat_completion(tool_calls=[tool_call("User", {"name": "Ada"})]), User)


@pytest.mark.parametrize("choices", [True, False])
async def test_wrapped_tasks_keep_order_and_raw_input(parse, choices):
    if choices:
        model = prepare_response_model(list[User])
        assert model is not None
        assert issubclass(model, IterableBase)
        raw = chat_completion(tool_calls=[tool_call(model.__name__, TASKS)])
        result = await parse(raw, model)
    else:
        raw = SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps(TASKS))])
        result = await parse(raw, UsersEnvelope, mode=Mode.JSON, strict=True)
    assert isinstance(result, ListResponse) and result == USERS
    assert result.get_raw_response() is raw


async def test_stream_protocol_follows_the_input(parse, asynchronous):
    partial, iterable = Partial[User], IterableModel(User)
    chunks = tool_chunks('{"name": "Ad', 'a", "age": 36}', name=partial.__name__)
    items = await parse(chunks, partial, stream=True)
    assert list(items) == [User.model_construct(name="Ad", age=None), USERS[0]]
    chunks = tool_chunks(json.dumps(TASKS), name=iterable.__name__)
    result = await parse(stream_source(chunks, asynchronous), iterable, stream=True)
    assert await collect_items(result, asynchronous) == USERS


@pytest.mark.parametrize(
    "model, reply",
    [
        pytest.param(Partial[User], USERS, id="snapshots"),
        pytest.param(UsersEnvelope, None, id="envelope"),
        pytest.param(ParallelBase(User), None, id="parallel"),
        pytest.param(IntegerAdapter, IntegerAdapter(content=42), id="scalar"),
        pytest.param(User, TASKS, id="mapping"),
    ],
)
async def test_keyword_only_extensions_preserve_their_result_shape(monkeypatch, parse, asynchronous, model, reply):
    raw = chat_completion(
        content=json.dumps(TASKS), tool_calls=[tool_call("User", user.model_dump(), user.name) for user in USERS]
    )

    parsed = reply
    if model is UsersEnvelope:
        parsed = model.model_validate_json(raw.choices[0].message.content)
    elif isinstance(model, ParallelBase):
        parsed = ListResponse.from_list(list(model.from_response(raw, mode=Mode.JSON)), raw_response=None)

    def parser(*, response, response_model, validation_context, strict, stream, is_async):
        assert response is raw
        assert response_model is model
        assert strict is True
        assert (validation_context, stream, is_async) == ({"id": 2}, reply is USERS, asynchronous)
        return parsed

    _install_parser(monkeypatch, parser)
    options = dict(mode=Mode.JSON, provider=Provider.UNKNOWN, validation_context={"id": 2})
    result = await parse(raw, model, strict=True, stream=reply is USERS, **options)
    if reply is None:
        assert isinstance(result, ListResponse) and result == USERS
        assert result.get_raw_response() is raw
    elif model is IntegerAdapter:
        assert result == 42
    else:
        assert result is reply


def test_handle_response_model_without_schema_preserves_request_kwargs() -> None:
    messages = turn("Hello")

    response_model, kwargs = handle_response_model(None, mode=Mode.TOOLS, provider=Provider.OPENAI, messages=messages)

    assert response_model is None
    assert kwargs == {"messages": messages}
    assert kwargs["messages"] is not messages


def test_is_typed_dict_distinguishes_typed_dicts_from_other_inputs() -> None:
    class UserDict(TypedDict):
        name: str
        age: int

    assert is_typed_dict(UserDict)
    assert not is_typed_dict(User)
    assert not is_typed_dict({"name": "Ada", "age": 36})


class Numbers(BaseModel, IterableBase[int]):
    tasks: list[int]


async def test_custom_model_returns_lazy_stream_or_list_with_raw_response(parse, asynchronous):
    class Custom(Numbers):
        @classmethod
        def from_response(cls, _completion, **kwargs):
            assert kwargs["provider"] is Provider.OPENAI
            return cls(tasks=[1, 2])

        @classmethod
        def from_streaming_response(cls, *_args, mode=None, **_kwargs):
            assert mode is Mode.TOOLS
            yield from [1, 2]

        @classmethod
        def from_streaming_response_async(cls, *args, mode=None, **kwargs):
            return async_items(cls.from_streaming_response(*args, mode=mode, **kwargs))

    raw = object()
    result = await parse(raw, Custom)
    assert isinstance(result, ListResponse)
    assert result._raw_response is raw
    source = async_items([raw]) if asynchronous else raw
    stream = await parse(source, Custom, stream=True)
    assert await collect_items(stream, asynchronous) == result == [1, 2]


def test_iterable_without_custom_from_response_uses_registry(monkeypatch):
    def parse(response, **_kwargs):
        return Numbers.model_validate(response)

    _install_parser(monkeypatch, parse)
    raw = {"tasks": [2, 1]}
    result = process_response(raw, response_model=Numbers, stream=False, mode=Mode.JSON, provider=Provider.UNKNOWN)
    assert result == [2, 1]
    assert result.get_raw_response() is raw


@given(st.sampled_from(["keyword", "positional", "opaque"]), st.text(), st.booleans())
def test_legacy_reask_invokes_an_extension_exactly_once(style, value, fail):
    """01469b69, 1c1c48b2. Pass the original history and isolate request edits even if a correction raises."""
    from instructor.v2.core.errors import FailedAttempt

    attempts = [FailedAttempt(1, ValueError("first"), value)]
    seen = []
    original = {"messages": [{"content": value}]}

    def positional(request, result, error, /):
        assert error.failed_attempts is attempts
        seen.append((result, error.args[0]))
        request["messages"][0]["content"] += "!"
        if fail:
            raise TypeError("inside handler")
        return request

    def keyword(*, kwargs, response, exception):
        return positional(kwargs, response, exception)

    class Opaque:
        __call__ = staticmethod(positional)

        @property
        def __signature__(self):
            raise ValueError("native signature")

    handler = {"keyword": keyword, "positional": positional, "opaque": Opaque()}[style]
    handlers = response_module.mode_registry.get_handlers(Provider.OPENAI, Mode.JSON)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(handlers, "reask_handler", handler)
        args = (original, Mode.JSON, value, ValueError("error"), Provider.OPENAI, attempts)
        if fail:
            with pytest.raises(TypeError, match="inside handler"):
                response_module.handle_reask_kwargs(*args)
        else:
            assert response_module.handle_reask_kwargs(*args) == {"messages": [{"content": value + "!"}]}
    assert seen == [(value, "error")]
    assert original == {"messages": [{"content": value}]}
