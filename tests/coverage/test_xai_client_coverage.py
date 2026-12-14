from __future__ import annotations

import json
from collections.abc import Iterable
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from hypothesis import given, strategies as st

pytest.importorskip("xai_sdk")

from pydantic import BaseModel, ValidationError, field_validator
from xai_sdk import AsyncClient, Client, chat as xchat
from xai_sdk.sync.chat import Client as ChatClient

from instructor import AsyncInstructor, Instructor, Message, Mode, Provider
from instructor.v2.core.errors import IncompleteOutputException, ResponseParsingError
from instructor.v2.core.exceptions import ValidationContextError
from instructor.v2.providers.xai import client as xai_client
from instructor.v2.providers.xai.handlers import XAIToolsHandler
from tests.coverage._streams import collect_items, mock_call, resolve, stream_source
from tests.v2._answers import sdk_response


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

    def __init__(self, asynchronous: bool, *, sampled=None, stream=()):
        self.sample = mock_call(asynchronous, return_value=sampled)
        self.parse = mock_call(asynchronous, return_value=None)
        self.stream = partial(stream_source, stream, asynchronous)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> ChatFactory:
        self.calls.append(kwargs)
        self.proto = ChatClient(Mock()).create(**kwargs).proto
        return self


def make_client(asynchronous, mode, *, sampled=None, stream=(), **defaults):
    factory = ChatFactory(asynchronous, sampled=sampled, stream=stream)
    sdk, wrapper = (AsyncClient, AsyncInstructor) if asynchronous else (Client, Instructor)
    native: Any = Mock(spec=sdk, chat=factory)
    wrapped = xai_client.from_xai(native, mode=mode, **defaults)
    assert type(wrapped) is wrapper
    return wrapped, factory


@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.PARALLEL_TOOLS])
async def test_unstructured_request_converts_messages_and_filters_instructor_args(asynchronous: bool, mode: Mode):
    raw = SimpleNamespace(content="plain answer")
    wrapped, factory = make_client(asynchronous, mode, sampled=raw, temperature=0.25)
    result = wrapped.create(
        response_model=None,
        messages=[MESSAGES[0], {"role": "user", "content": "{{ request }}"}],
        model="grok-test",
        max_retries=2,
        context={"request": "Return an answer"},
        validation_context={"ignored": True} if mode is Mode.TOOLS else None,
    )
    assert await resolve(result, asynchronous) is raw
    assert (wrapped.mode, wrapped.provider) == (mode, Provider.XAI)
    expected = [xchat.system(xchat.text("Be precise")), xchat.user(xchat.text("Return an answer"))]
    assert factory.calls == [dict(model="grok-test", messages=expected, temperature=0.25)]


@pytest.mark.parametrize("mode", [Mode.JSON_SCHEMA, Mode.TOOLS, Mode.MD_JSON])
@given(seed=st.integers(-10, 10))
async def test_native_renders_and_caches_one_request_per_context(asynchronous, mode, seed):
    """#3139. Context renders native text before protobuf conversion and partitions the request cache."""
    from instructor.cache import AutoCache

    raw = SimpleNamespace(content='{"answer":2}')
    wrapped, factory = make_client(asynchronous, mode, model="grok", sampled=raw)
    turns: list[Message] = [
        {"role": "system", "content": "Use {{ n }}"},
        {"role": "user", "content": [{"type": "text", "text": "{{ n }}"}]},
    ]
    cache = AutoCache()
    for n, calls in ((seed, 1), (seed, 1), (seed + 1, 2)):
        result = await resolve(wrapped.create(Answer, turns, context={"n": n}, cache=cache), asynchronous)
        assert (result.answer, len(factory.calls)) == (2, calls)
        system, user, *_ = factory.calls[-1]["messages"]
        assert system.content[0].text.startswith(f"Use {n}")
        assert user.content[0].text == str(n)
    assert (turns[0]["content"], turns[1]["content"][0]["text"]) == ("Use {{ n }}", "{{ n }}")
    assert wrapped.default_model == "grok"


@pytest.mark.parametrize("choice", ["auto", "none", "required"])
async def test_native_tool_policy_reaches_the_wire(asynchronous, choice):
    raw = SimpleNamespace(content='{"answer": 2}')
    wrapped, factory = make_client(asynchronous, Mode.TOOLS, sampled=raw)
    await resolve(wrapped.create(Answer, MESSAGES, model="grok", tool_choice=choice), asynchronous)
    assert factory.proto.tool_choice.mode == getattr(xchat.chat_pb2, f"TOOL_MODE_{choice.upper()}")


@pytest.mark.parametrize("stream,error", [(False, ResponseParsingError), (True, IncompleteOutputException)])
@pytest.mark.parametrize(
    "others,names,answer",
    [([], [""], 0), (["Side"], [], None), (["Side"], [""], None), (["Side"], ["Side", "", "Result"], 2)],
    ids=["sole", "text", "ambiguous", "mixed"],
)
async def test_native_tools_require_the_name_submitted_after_hooks(asynchronous, stream, error, others, names, answer):
    calls = [(name, {"answer": index}) for index, name in enumerate(names)]
    raw = sdk_response(Provider.XAI, calls, text='{"answer": 99}')
    wrapped, factory = make_client(asynchronous, Mode.TOOLS, model="grok", tools=[])

    def declare(_xai_tool, tools):
        _xai_tool["name"] = "Result"
        tools.extend(xchat.tool(name, "", {}) for name in others)

        def reply():
            _xai_tool["name"] = "Side"
            tools.clear()
            return raw

        factory.sample.side_effect = reply
        factory.stream = lambda: stream_source([(reply(), None)], asynchronous)

    wrapped.on("completion:kwargs", declare)
    with pytest.raises(error, match="Result") if answer is None else nullcontext():
        if stream:
            (result,) = await collect_items(wrapped.create_partial(Answer, MESSAGES), asynchronous)
        else:
            result = await resolve(wrapped.create(Answer, MESSAGES), asynchronous)
        assert result.answer == answer
    assert [t.function.name for t in factory.proto.tools] == [*others, "Result"]


async def test_native_custom_parser_keeps_its_signature(monkeypatch, asynchronous):
    from instructor.v2.core.registry import mode_registry

    raw = object()
    wrapped, _ = make_client(asynchronous, Mode.TOOLS, sampled=raw)

    def parse(*, response, response_model, validation_context, strict, stream, is_async):
        assert response is raw and is_async == asynchronous
        assert (validation_context, strict, stream) == (None, True, False)
        return response_model(answer=7)

    monkeypatch.setattr(mode_registry.get_handlers(Provider.XAI, Mode.TOOLS), "response_parser", parse)
    result = wrapped.create_fn(Answer, messages=MESSAGES, model="grok")
    assert (await resolve(result, asynchronous)).answer == 7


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
        assert answer.answer == 12
        assert original is raw
    assert factory.proto.response_format.schema
    factory.parse.assert_not_called()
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
@pytest.mark.parametrize(
    "method,chunks,expected",
    [
        ("create_iterable", ("IterableAnswer", '{"tasks":[{"answer":1},', '{"answer":2}]}'), [1, 2]),
        ("create_partial", ("PartialAnswer", '{"answer":', "7}"), [None, 7]),
    ],
    ids=["items", "snapshots"],
)
async def test_native_stream_returns_items_or_snapshots(asynchronous, mode, method, chunks, expected):
    wrapped, factory = make_client(asynchronous, mode, stream=stream_chunks(mode, *chunks))
    updates = getattr(wrapped, method)(response_model=Answer, messages=MESSAGES, model="grok")
    assert hasattr(updates, "__anext__" if asynchronous else "__next__")
    output = await collect_items(updates, asynchronous)
    assert [item.answer for item in output] == expected
    assert output[-1].model_dump() == {"answer": expected[-1]}
    if mode == Mode.JSON_SCHEMA:
        assert factory.proto.response_format.schema


answers = st.lists(st.builds(Answer, answer=st.integers()), max_size=6)


@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.JSON_SCHEMA])
@pytest.mark.parametrize(
    "model,name,values",
    [
        (Answer, "Answer", st.integers().map(lambda n: ({"answer": n}, n))),
        (int, "Response", st.integers().map(lambda n: ({"content": n}, n))),
        (Answer | None, "Response", st.just(({"content": None}, None))),
        (list[Answer], "IterableAnswer", answers.map(lambda rows: ({"tasks": [a.model_dump() for a in rows]}, rows))),
    ],
    ids=["model", "scalar", "optional", "list"],
)
@given(data=st.data())
async def test_native_client_unwraps_each_response_shape(asynchronous, mode, model, name, values, data):
    """bc375d8c. Both xAI methods retain the raw reply for models, lists, scalars and optional values."""
    from instructor.v2.core.response_model import prepare_response_model

    wrapped, factory = make_client(asynchronous, mode)
    payload, expected = data.draw(values)
    create = partial(wrapped.create_with_completion, MESSAGES, model, model="grok")
    shape = Answer if model is Answer else prepare_response_model(model)
    if mode is Mode.TOOLS:
        raw = factory.sample.return_value = sdk_response(Provider.XAI, [(name, payload)])
        result, completion = await resolve(create(strict=False), asynchronous)
        (tool,) = factory.proto.tools
        assert factory.proto.tool_choice.function_name == tool.function.name == name
    else:
        raw = sdk_response(Provider.XAI, [], text=json.dumps(payload))
        factory.parse.return_value = raw, shape.model_validate(payload)
        result, completion = await resolve(create(), asynchronous)
        factory.parse.assert_called_once_with(shape)
    assert completion is raw
    assert factory.calls[-1]["model"] == "grok"
    if model is Answer:
        assert isinstance(result, Answer)
        assert vars(result)["_raw_response"] is raw
        result = result.answer
    assert result == expected


@pytest.mark.parametrize("mode,missing", [(Mode.TOOLS, "No tool calls"), (Mode.MD_JSON, "Could not extract JSON")])
async def test_native_fallback_shapes_and_invalid_replies(asynchronous, mode, missing):
    wrapped, factory = make_client(asynchronous, mode)
    markdown = mode is Mode.MD_JSON
    text = '{"answer":7}'
    shapes = (dict(content=text), dict(content=[text]), dict(text=f"```json\n{text}\n```"))
    for messages, fields in zip((MESSAGES[1:], MESSAGES, MESSAGES), shapes, strict=True):
        raw = factory.sample.return_value = SimpleNamespace(tool_calls=[], **fields)
        # Native Markdown samples an ordinary model even when streaming was requested.
        result = await resolve(wrapped.create(Answer, messages, model="grok", stream=markdown), asynchronous)
        assert (result.answer, wrapped.mode) == (7, mode)
        assert result._raw_response is raw
    if markdown:
        systems = [call["messages"][0] for call in factory.calls]
        assert all(m.role == xchat.system("").role for m in systems)
        assert all(p in m.content[0].text for m in systems for p in ("Return your answer as JSON", '"answer"'))
    for content in ([], {"answer": 7}):
        factory.sample.return_value = SimpleNamespace(tool_calls=[], content=content)
        with pytest.raises(ValueError, match=missing):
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
