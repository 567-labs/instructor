from __future__ import annotations

import json
from collections.abc import Iterable
from functools import partial
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import pytest
from hypothesis import given, strategies as st

from instructor.v2.core.mode import reset_deprecated_mode_warnings

pytest.importorskip("xai_sdk")

from pydantic import BaseModel, ValidationError, field_validator
from xai_sdk import chat as xchat
from xai_sdk.aio.client import Client as XAIAsyncClient
from xai_sdk.sync.client import Client as XAISyncClient

from instructor import Message
from instructor.v2.core.client import AsyncInstructor, Instructor
from instructor.v2.core.errors import ClientError, ModeError
from instructor.v2.core.exceptions import ValidationContextError
from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from instructor.v2.providers.xai import client as xai_client
from instructor.v2.providers.xai.handlers import XAIToolsHandler
from tests.coverage._streams import async_items, collect_items, resolve


class Answer(BaseModel):
    """An answer returned by Grok."""

    answer: int


class Reason(BaseModel):
    """A reason returned by Grok."""

    reason: str


MESSAGES: list[Message] = [{"role": "system", "content": "Be precise"}, {"role": "user", "content": "Return an answer"}]


def tool_call(name: str, arguments: str, tool_id: str = "call-1") -> Any:
    return xchat.chat_pb2.ToolCall(id=tool_id, function={"name": name, "arguments": arguments})


class ChatFactory:
    """Exercise native protobuf requests and replace only SDK I/O."""

    def __init__(self, asynchronous: bool, *, sampled=None, parsed=None, stream=()):
        invoke = AsyncMock if asynchronous else Mock
        self.sample = invoke(return_value=sampled)
        self.parse = invoke(return_value=parsed)
        self.stream = lambda: async_items(stream) if asynchronous else iter(stream)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> ChatFactory:
        self.calls.append(kwargs)
        from xai_sdk.sync.chat import Client

        self.proto = Client(Mock()).create(**kwargs).proto
        return self


def make_client(
    asynchronous: bool, mode: Mode, *, defaults: dict[str, Any] | None = None, **responses: Any
) -> tuple[Instructor | AsyncInstructor, ChatFactory]:
    factory = ChatFactory(asynchronous, **responses)
    native: Any = Mock(spec=XAIAsyncClient if asynchronous else XAISyncClient, chat=factory)
    wrapped = xai_client.from_xai(native, mode=mode, **(defaults or {}))
    assert isinstance(wrapped, Instructor)
    assert isinstance(wrapped, AsyncInstructor) == asynchronous
    return wrapped, factory


def test_factory_rejects_unsupported_modes_and_invalid_client_types() -> None:
    native: Any = Mock(spec=XAISyncClient)

    with pytest.raises(ModeError, match="xai") as unsupported:
        xai_client.from_xai(native, mode=Mode.ANTHROPIC_JSON)
    assert "tool_call" in str(unsupported.value)

    with pytest.raises(ClientError, match="Got: object"):
        xai_client.from_xai(cast(Any, object()), mode=Mode.TOOLS)


@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.PARALLEL_TOOLS])
async def test_unstructured_request_converts_messages_and_filters_instructor_args(asynchronous: bool, mode: Mode):
    raw = SimpleNamespace(content="plain answer")
    wrapped, factory = make_client(asynchronous, mode, sampled=raw, defaults={"temperature": 0.25})
    result = wrapped.create(
        response_model=None,
        messages=[MESSAGES[0], {"role": "user", "content": "{{ request }}"}],
        model="grok-test",
        max_retries=2,
        context={"request": "Return an answer"},
        validation_context={"ignored": True} if mode is Mode.TOOLS else None,
    )
    assert await resolve(result, asynchronous) is raw
    assert wrapped.mode is mode and wrapped.provider is Provider.XAI
    expected = [xchat.system(xchat.text("Be precise")), xchat.user(xchat.text("Return an answer"))]
    assert factory.calls == [dict(model="grok-test", messages=expected, temperature=0.25)]


@pytest.mark.parametrize("mode", [Mode.JSON_SCHEMA, Mode.TOOLS, Mode.MD_JSON])
@given(seed=st.integers(-10, 10))
async def test_native_renders_and_caches_one_request_per_context(asynchronous, mode, seed):
    """#3139. Context renders native text before protobuf conversion and partitions the request cache."""
    from instructor.cache import AutoCache

    raw = SimpleNamespace(content='{"answer":2}')
    wrapped, factory = make_client(asynchronous, mode, defaults={"model": "grok"}, sampled=raw)
    turns: list[Message] = [
        {"role": "system", "content": "Use {{ n }}"},
        {"role": "user", "content": [{"type": "text", "text": "{{ n }}"}]},
    ]
    cache = AutoCache()
    for n, calls in ((seed, 1), (seed, 1), (seed + 1, 2)):
        result = await resolve(wrapped.create(Answer, turns, context={"n": n}, cache=cache), asynchronous)
        assert result.answer == 2 and len(factory.calls) == calls
        system, user, *_ = factory.calls[-1]["messages"]
        assert system.content[0].text.startswith(f"Use {n}") and user.content[0].text == str(n)
    assert turns[0]["content"] == "Use {{ n }}" and turns[1]["content"][0]["text"] == "{{ n }}"
    assert wrapped.default_model == "grok"


async def test_json_schema_parse_attaches_raw_response(asynchronous: bool) -> None:
    raw = SimpleNamespace(id="raw-async" if asynchronous else "raw-sync")
    wrapped, factory = make_client(asynchronous, Mode.JSON_SCHEMA, parsed=(raw, Answer(answer=7)))
    result = await resolve(wrapped.create_fn(response_model=Answer, messages=MESSAGES, model="grok"), asynchronous)
    assert result.model_dump() == {"answer": 7}
    assert result._raw_response is raw
    factory.parse.assert_called_once_with(Answer)
    assert factory.calls[0]["model"] == "grok"

    from instructor.v2.core.response_model import prepare_response_model

    optional = Answer | None
    factory.parse.return_value = raw, prepare_response_model(optional).model_validate({"content": None})
    answer, completion = await resolve(wrapped.create_with_completion(MESSAGES, optional, model="grok"), asynchronous)
    assert answer is None and completion is raw
    assert issubclass(factory.parse.call_args.args[0], BaseModel)


@pytest.mark.parametrize("choice", ["auto", "none", "required"])
async def test_native_tool_policy_reaches_the_wire(asynchronous, choice):
    raw = SimpleNamespace(content='{"answer": 2}')
    wrapped, factory = make_client(asynchronous, Mode.TOOLS, sampled=raw)
    await resolve(wrapped.create(Answer, MESSAGES, model="grok", tool_choice=choice), asynchronous)
    assert factory.proto.tool_choice.mode == getattr(xchat.chat_pb2, f"TOOL_MODE_{choice.upper()}")


async def test_native_schema_validates_once_with_caller_options(asynchronous):
    from tests.v2._answers import Answer as Scaled

    raw = SimpleNamespace(content='{"answer": "4"}')
    wrapped, factory = make_client(asynchronous, Mode.JSON_SCHEMA, sampled=raw)
    create = partial(wrapped.create_with_completion, MESSAGES, Scaled, model="grok", context={"scale": 3})
    with pytest.raises(ValidationError):
        await resolve(create(strict=True), asynchronous)
    factory.sample.assert_called_once()
    for call in (create, partial(create, strict=False), partial(create, validation_context=None)):
        answer, original = await resolve(call(), asynchronous)
        assert answer.answer == 12 and original is raw
    assert factory.proto.response_format.schema and not factory.parse.called
    with pytest.warns(DeprecationWarning, match="Use 'context'"):
        answer, _ = await resolve(create(context=None, validation_context={"scale": 3}), asynchronous)
        assert answer.answer == 12
    before = len(factory.calls)
    with pytest.raises(ValidationContextError, match="Cannot provide both"):
        await resolve(create(validation_context={}), asynchronous)
    assert len(factory.calls) == before


def stream_chunks(mode: Mode, name: str, first: str, second: str) -> list[tuple[Any, Any]]:
    # JSON text arrives in deltas. Tool calls carry cumulative arguments.
    if mode in (Mode.JSON_SCHEMA, Mode.MD_JSON):
        return [(None, SimpleNamespace(content=part)) for part in (first, second)]
    return [(SimpleNamespace(tool_calls=[tool_call(name, part)]), None) for part in (first, first + second)]


@pytest.mark.parametrize("mode", [Mode.JSON_SCHEMA, Mode.TOOLS, Mode.MD_JSON])
@pytest.mark.parametrize("many", [True, False], ids=["items", "snapshots"])
async def test_native_stream_returns_items_or_snapshots(asynchronous, mode, many):
    chunks = (
        ("IterableAnswer", '{"tasks":[{"answer":1},', '{"answer":2}]}')
        if many
        else ("PartialAnswer", '{"answer":', "7}")
    )
    wrapped, factory = make_client(asynchronous, mode, stream=stream_chunks(mode, *chunks))
    create = wrapped.create_iterable if many else wrapped.create_partial
    updates = create(response_model=Answer, messages=MESSAGES, model="grok")
    assert hasattr(updates, "__anext__" if asynchronous else "__next__")
    output = await collect_items(updates, asynchronous)
    assert [item.answer for item in output] == ([1, 2] if many else [None, 7])
    assert output[-1].model_dump() == {"answer": 2 if many else 7}
    if mode == Mode.JSON_SCHEMA:
        assert factory.proto.response_format.schema


@given(value=st.integers(), items=st.lists(st.integers(), max_size=6))
async def test_native_tools_prepare_validate_and_unwrap_each_response_shape(asynchronous, value, items):
    """bc375d8c. Native tools accept models, lists and scalar annotations."""
    wrapped, factory = make_client(asynchronous, Mode.TOOLS)
    answers = [Answer(answer=i) for i in items]
    for model, document, expected in (
        (Answer, {"answer": value}, value),
        (int, {"content": value}, value),
        (Answer | None, {"content": None}, None),
        (list[Answer], {"tasks": [a.model_dump() for a in answers]}, answers),
    ):
        name = "Answer" if model is Answer else "IterableAnswer" if "tasks" in document else "Response"
        raw = SimpleNamespace(tool_calls=[tool_call(name, json.dumps(document))])
        factory.sample.return_value = raw
        result, completion = await resolve(
            wrapped.create_with_completion(MESSAGES, model, model="grok", strict=False), asynchronous
        )
        assert completion is raw
        if model is Answer:
            assert result._raw_response is raw
            assert isinstance(result, Answer)
            result = result.answer
        assert result == expected
        (tool,) = factory.proto.tools
        assert factory.proto.tool_choice.function_name == tool.function.name


@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.MD_JSON])
async def test_native_fallback_shapes_and_invalid_replies(asynchronous, mode):
    wrapped, factory = make_client(asynchronous, mode)
    text = '{"answer":7}'
    for i, fields in enumerate((dict(content=text), dict(content=[text]), dict(text=f"```json\n{text}\n```"))):
        raw = SimpleNamespace(tool_calls=[], **fields)
        factory.sample.return_value = raw
        result = await resolve(wrapped.create(Answer, MESSAGES if i else MESSAGES[1:], model="grok"), asynchronous)
        assert result.answer == 7 and result._raw_response is raw and wrapped.mode is mode
        if mode == Mode.MD_JSON:
            system = factory.calls[-1]["messages"][0]
            assert system.role == xchat.system("").role
            assert "Return your answer as JSON" in system.content[0].text and '"answer"' in system.content[0].text
    for content in ([], {"answer": 7}):
        factory.sample.return_value = SimpleNamespace(tool_calls=[], content=content)
        with pytest.raises(ValueError, match="No tool calls" if mode == Mode.TOOLS else "Could not extract JSON"):
            await resolve(wrapped.create(Answer, MESSAGES, model="grok"), asynchronous)


class ContextText(BaseModel):
    value: str

    @field_validator("value")
    @classmethod
    def suffix(cls, value, info):
        return value + info.context["suffix"]


@given(st.integers(0, 31), st.text(max_size=20))
def test_tool_validation_agrees_with_the_registry_for_raw_controls(code, suffix):
    arg = '{"value":"' + chr(code) + '"}'
    raw = SimpleNamespace(tool_calls=[tool_call("ContextText", arg)])
    context = {"suffix": suffix}
    wrapped, _ = make_client(False, Mode.TOOLS, sampled=raw)
    for parse in (
        lambda strict: wrapped.create(ContextText, MESSAGES, model="grok", strict=strict, context=context),
        lambda strict: XAIToolsHandler().parse_response(raw, ContextText, context, strict),
    ):
        assert isinstance(result := parse(False), ContextText) and result.value == chr(code) + suffix
        with pytest.raises(ValidationError):
            parse(True)


async def test_parallel_tools_register_each_schema_and_parse_known_calls(asynchronous: bool) -> None:
    response = SimpleNamespace(
        tool_calls=[tool_call("Answer", '{"answer":7}'), tool_call("Reason", '{"reason":"checked"}', "call-3")]
    )
    wrapped, factory = make_client(asynchronous, Mode.PARALLEL_TOOLS, sampled=response)
    result = wrapped.create(Iterable[Answer | Reason], MESSAGES, model="grok", validation_feedback="compact")
    iterator = await resolve(result, asynchronous)
    assert [item.model_dump() for item in iterator] == [{"answer": 7}, {"reason": "checked"}]
    assert len(factory.calls) == 1
    assert "validation_feedback" not in factory.calls[0]
    assert [tool.function.name for tool in factory.proto.tools] == ["Answer", "Reason"]


@pytest.mark.parametrize(
    ("deprecated_mode", "replacement"), [(Mode.XAI_TOOLS, Mode.TOOLS), (Mode.XAI_JSON, Mode.MD_JSON)]
)
def test_deprecated_xai_modes_warn_and_normalize(deprecated_mode: Mode, replacement: Mode) -> None:
    reset_deprecated_mode_warnings()
    with pytest.warns(DeprecationWarning, match=f"Use Mode\\.{replacement.name} instead"):
        wrapped, _ = make_client(False, deprecated_mode)

    assert wrapped.mode is replacement


@pytest.mark.parametrize(
    "mode,options,reason",
    [
        (Mode.TOOLS, {"validation_feedback": "compact"}, "requires PARALLEL_TOOLS"),
        (Mode.JSON_SCHEMA, {"cache_namespace": ""}, "non-empty string"),
        (Mode.JSON_SCHEMA, {"stream": True}, "Unsupported response model.*Answer"),
        (Mode.TOOLS, {"stream": True}, "Unsupported response model.*Answer"),
        (Mode.TOOLS, {"token_budget": 100}, "not supported for xAI"),
        (Mode.PARALLEL_TOOLS, {"token_budget": 42}, "not supported for xAI"),
    ],
)
async def test_unsupported_policies_fail_before_native_call(asynchronous, mode, options, reason):
    wrapped, factory = make_client(asynchronous, mode)
    with pytest.raises(ValueError, match=reason):
        await resolve(wrapped.create_fn(Answer, messages=MESSAGES, model="grok", **options), asynchronous)
    assert not factory.calls
