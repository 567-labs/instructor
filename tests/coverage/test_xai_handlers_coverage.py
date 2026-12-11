"""Offline coverage for the xAI v2 request, retry, and response handlers."""

from __future__ import annotations

import json
import runpy
import sys
from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any, cast

import pytest
from hypothesis import given, strategies as st

pytest.importorskip("xai_sdk")

from pydantic import BaseModel, ValidationError
from xai_sdk import chat

from instructor.v2.core.errors import ConfigurationError, ResponseParsingError
from instructor.v2.dsl.iterable import IterableModel
from instructor.v2.dsl.parallel import ParallelBase
from instructor.v2.dsl.partial import Partial
from instructor.v2.providers.xai import client, handlers
from tests.coverage._streams import collect_chunks, parse_stream


class Answer(BaseModel):
    """A numeric answer returned by Grok."""

    answer: float


class User(BaseModel):
    """A user returned by Grok."""

    name: str
    age: int


def _tool_call(name: str, arguments: dict[str, Any] | str | None, tool_id: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(id=tool_id, function=SimpleNamespace(name=name, arguments=arguments))


def _chunk(*, content: str | None = None, tool_calls: list[Any] | None = None, wrapped: bool = True) -> SimpleNamespace:
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    if wrapped:
        return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])
    return SimpleNamespace(delta=delta)


def test_optional_xai_sdk_import_has_a_clear_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Importing the provider without its optional SDK must fail only on use."""
    monkeypatch.setitem(sys.modules, "xai_sdk", None)

    isolated = runpy.run_path(handlers.__file__, run_name="xai_without_sdk")

    assert isolated["xchat"] is None
    with pytest.raises(ImportError, match="xai_sdk is required"):
        isolated["_convert_messages"]([{"role": "user", "content": "hello"}])


@given(text=st.text())
def test_client_and_legacy_requests_preserve_native_messages_and_schema(text: str):
    roles = ("user", "assistant", "system", "tool")
    messages = [{"role": role, "content": text} for role in roles]
    expected = [make(chat.text(text)) for make in (chat.user, chat.assistant, chat.system)]
    expected.append(chat.tool_result(text))
    assert client._convert_messages(messages) == expected
    request = dict(messages=messages, max_retries=3, context={}, hooks=object(), temperature=0)
    clean = dict(messages=messages, x_messages=expected, temperature=0)
    assert handlers.handle_xai_json(Answer, request.copy()) == (Answer, clean)
    assert handlers.handle_xai_tools(None, request.copy()) == (None, clean)
    model, kwargs = handlers.handle_xai_tools(Answer, request.copy())
    function = kwargs.pop("tool").function
    assert (model, kwargs) == (Answer, clean)
    assert (function.name, function.description) == ("Answer", Answer.__doc__)
    assert json.loads(function.parameters) == Answer.model_json_schema()


@pytest.mark.parametrize("convert", [client._convert_messages, handlers._convert_messages])
def test_messages_reject_unsupported_content_and_roles(convert):
    for role, content in (("user", ["bad"]), ("user", [{"type": "image_url", "image_url": "bad"}]), ("tool", [])):
        with pytest.raises(ValueError, match="Only string content"):
            convert([{"role": role, "content": content}])
    with pytest.raises(ValueError, match="Unsupported role: developer"):
        convert([{"role": "developer", "content": "rules"}])


@given(answer=st.text(), reason=st.text())
def test_legacy_and_parallel_reasks_preserve_the_failed_response(answer, reason):
    response = SimpleNamespace(text=answer)
    error = ValueError(reason)
    original = {"messages": []}
    retry = handlers.reask_xai_json(original, response, error)
    assert retry is not original and retry["messages"] is original["messages"]
    (user,) = retry["messages"]
    assert user["role"] == "user" and str(response) in user["content"]
    assert f"Validation Errors found:\n{reason}" in user["content"]
    for reask in (handlers.reask_xai_tools, handlers.XAIParallelToolsHandler().handle_reask):
        retry = reask(original, response, error)
        assert retry is not original
        assistant, user = retry["messages"][-2:]
        assert assistant == {"role": "assistant", "content": str(response)}
        assert user["role"] == "user" and f"Validation Error found:\n{reason}" in user["content"]


def test_streaming_flags_only_track_streamable_models_and_are_consumed_once():
    handler = handlers.XAIToolsHandler()
    sources = [IterableModel(User), Partial[Answer]]
    handler.mark_streaming_model(None, True)
    handler.mark_streaming_model(Answer, False)
    for model in (None, Answer, *sources):
        handler._register_streaming_from_kwargs(model, {"stream": True})
    for model in (None, Answer, ParallelBase(Answer), *sources):
        assert handler._consume_streaming_flag(model) == (model in sources)
        assert not handler._consume_streaming_flag(model)


@pytest.mark.parametrize("ref", [None, "call-1"])
async def test_identified_and_anonymous_cumulative_tool_deltas(asynchronous, ref):
    chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=None)]),
        _chunk(tool_calls=[SimpleNamespace(id="ignored", function=None)]),
        _chunk(tool_calls=[_tool_call("Answer", '{"answer":', ref)]),
        _chunk(tool_calls=[_tool_call("Answer", '{"answer": 4', ref)]),
        _chunk(tool_calls=[_tool_call("Answer", '{"answer": 4.0}', "call-2")]),
    ]
    chunks.append(chunks[-1])
    result = await collect_chunks(handlers.XAIToolsHandler(), chunks, asynchronous)
    assert "".join(result) == '{"answer": 4.0}'


async def test_content_and_fences_in_xai_streams(asynchronous):
    plain = [SimpleNamespace(delta=None)]
    plain.extend(_chunk(content=text, wrapped=False) for text in [None, '{"answer": ', "5.0}"])
    assert "".join(await collect_chunks(handlers.XAIJSONSchemaHandler(), plain, asynchronous)) == '{"answer": 5.0}'
    fenced = [_chunk(content=t) for t in ("Result:\n```json\n", '{"answer": 6.0}', "\n```")]
    assert "".join(await collect_chunks(handlers.XAIMDJSONHandler(), fenced, asynchronous)) == '{"answer": 6.0}'
    assert not await collect_chunks(handlers.XAIParallelToolsHandler(), fenced, asynchronous)


@pytest.mark.parametrize("tools", [True, False])
async def test_iterable_parser_reads_both_stream_shapes(asynchronous, tools):
    handler = handlers.XAIToolsHandler() if tools else handlers.XAIJSONSchemaHandler()
    model, request = handler.prepare_request(IterableModel(User), {"stream": True})
    assert model is not None and request["stream"] is True
    first = '{"tasks": [{"name":"Ada"'
    rest = ', "age": 31}, {"name":"Lin", "age": 29}]}'
    if tools:
        chunks = [_chunk(tool_calls=[_tool_call("IterableUser", text, "users")]) for text in (first, first + rest)]
    else:
        assert request["_xai_json_schema"]["name"] == model.__name__
        chunks = [_chunk(content=text) for text in (first, rest)]
    items = await parse_stream(handler, model, chunks, asynchronous, validation_context={"id": "users"}, strict=True)
    assert [(item.name, item.age) for item in items] == [("Ada", 31), ("Lin", 29)]


@pytest.mark.parametrize("markdown", [False, True])
async def test_partial_updates_include_the_complete_answer(asynchronous, markdown):
    handler = handlers.XAIMDJSONHandler() if markdown else handlers.XAIJSONSchemaHandler()
    model, request = handler.prepare_request(Partial[Answer], {"messages": [], "stream": True})
    parts = ['{"answer":1', "2.0}"]
    if markdown:
        assert request["messages"][0]["role"] == "system"
        parts = ["```json\n", *parts, "\n```"]
    updates = await parse_stream(handler, model, [_chunk(content=p) for p in parts], asynchronous, strict=True)
    assert updates[-1].answer == 12.0


def test_custom_stream_model_receives_context_and_strictness():
    handler = handlers.XAIJSONSchemaHandler()

    class StreamingAnswer(BaseModel):
        answer: float

        @classmethod
        def from_streaming_response(
            cls, completion: Iterable[Any], stream_extractor: Any, **kwargs: Any
        ) -> Iterable[StreamingAnswer]:
            assert kwargs == {"context": {"request_id": "custom"}, "strict": False}
            payload = "".join(stream_extractor(completion))
            yield cls.model_validate_json(payload, **kwargs)

    sync_result = handler._parse_streaming_response(
        StreamingAnswer, [_chunk(content='{"answer": 13.0}')], validation_context={"request_id": "custom"}, strict=False
    )

    assert [item.answer for item in sync_result] == [13.0]


async def test_empty_stream_without_validation_options(asynchronous):
    handler = handlers.XAIJSONSchemaHandler()
    items = await parse_stream(handler, IterableModel(User), [], asynchronous, stream=True, strict=None)
    assert not items


@given(number=st.integers(-1000, 1000), name=st.text())
def test_parallel_reply_preserves_order_and_accepts_object_and_json_arguments(number, name):
    handler = handlers.XAIParallelToolsHandler()
    model = cast(type[BaseModel], Iterable[Answer | User])
    request = {"messages": []}
    missing, original = handler.prepare_request(None, request)
    assert missing is None and original is request
    prepared, opts = handler.prepare_request(model, request)
    assert isinstance(prepared, ParallelBase)
    assert [tool["function"]["name"] for tool in opts["_xai_tools"]] == ["Answer", "User"]
    calls = [_tool_call("Answer", {"answer": number}), _tool_call("User", json.dumps({"name": name, "age": 31}))]
    reply = SimpleNamespace(tool_calls=calls)
    answer, user = handler.parse_response(reply, model, strict=True)
    assert type(answer) is Answer and answer.answer == number
    assert type(user) is User and (user.name, user.age) == (name, 31)
    with pytest.raises(ResponseParsingError, match="No tool calls"):
        handler.parse_response(SimpleNamespace(tool_calls=None), model)
    with pytest.raises(ConfigurationError, match="stream=True is not supported"):
        handler.prepare_request(model, {"stream": True})


def test_schema_rejects_refusals_and_unparsed_pairs():
    parse = handlers.XAIJSONSchemaHandler().parse_response
    assert parse(SimpleNamespace(content=['{"answer":16.0}']), Answer, strict=True).answer == 16
    for raw in (SimpleNamespace(refusal="declined"), SimpleNamespace(content={"answer": 4}), (object(), {"answer": 4})):
        with pytest.raises(ValueError, match="Could not parse xAI response"):
            parse(raw, Answer)
    with pytest.raises(ValidationError, match="answer"):
        handlers.XAIMDJSONHandler().parse_response(
            SimpleNamespace(text='```json\n{"answer":"bad"}\n```'), Answer, strict=True
        )


@given(text=st.text())
def test_markdown_instructions_preserve_native_system_blocks(text):
    handler = handlers.XAIMDJSONHandler()
    url = "https://example.org/input.png"
    image = {"type": "image_url", "image_url": {"url": url, "detail": "high"}}
    blocks = [{"type": "text", "text": text}, image]
    for messages in ([], [{"role": "system", "content": []}], [{"role": "system", "content": blocks}]):
        _, request = handler.prepare_request(Answer, {"messages": messages})
        first, last = request["messages"]
        assert first["role"] == "system" and last["role"] == "user"
        assert "```json codeblock" in last["content"]
        content = first["content"]
        assert "json_schema" in (content[0]["text"] if isinstance(content, list) else content)
        if messages and messages[0]["content"] is blocks:
            assert content[0]["text"].startswith(text)
            assert content[1] == image and blocks[0]["text"] == text
            native = client._add_md_json_instructions(messages, Answer)
            (sent,) = client._convert_messages(native)
            assert sent.content[0].text.startswith(text) and "Return your answer as JSON" in sent.content[0].text
            assert sent.content[1] == chat.image(url, detail="high") and blocks[0]["text"] == text


def test_first_xai_item_needs_no_lookahead_and_closes_the_source():
    closed = []

    def events():
        try:
            yield _chunk(content='{"tasks":[{"name":"Ada","age":31},')
            pytest.fail("the complete first item must be available immediately")
        finally:
            closed.append(True)

    items = handlers.XAIJSONSchemaHandler().parse_response(events(), IterableModel(User), stream=True)
    assert next(items).name == "Ada"
    items.close()
    assert closed == [True]


@given(text=st.text(), reason=st.sampled_from((0, 1, 2, 3)))
def test_xai_stream_wire_rename_preserves_content_and_stop_reason(text: str, reason: int):
    from instructor.v2.core.errors import IncompleteOutputException

    handler = handlers.XAIJSONSchemaHandler()
    outputs = [
        SimpleNamespace(delta=SimpleNamespace(role=5, content="tool result"), finish_reason=1),
        SimpleNamespace(delta=SimpleNamespace(role=2, content=text), finish_reason=reason),
    ]
    for field in ("choices", "outputs"):
        chunk = SimpleNamespace(**{field: outputs})
        events = handler.extract_streaming_json([chunk])
        if text:
            assert next(events) == text
        if reason in (1, 2):
            with pytest.raises(IncompleteOutputException) as exc:
                next(events)
            assert exc.value.last_completion is chunk
        else:
            assert list(events) == []
