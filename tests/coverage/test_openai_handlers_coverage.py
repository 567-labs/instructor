from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from hypothesis import given, strategies as st
from openai.types.responses import (
    Response,
    ResponseFunctionToolCall,
    ResponseOutputItemAddedEvent,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseTextDeltaEvent,
)

from instructor.v2.core.errors import ResponseParsingError
from instructor.v2.core.mode import Mode
from instructor.v2.dsl.partial import Partial
from instructor.v2.providers.openai import handlers
from instructor.v2.providers.openai.handlers import (
    OpenAIHandlerBase,
    OpenAIResponsesToolsHandler,
    OpenAIToolsHandler,
    reask_default,
    reask_responses_tools,
    reask_tools,
)
from tests._models import turn
from tests.coverage._openai import chat_chunk, chat_completion, response_deltas, tool_call
from tests.coverage._streams import collect_chunks, parse_stream
from tests.v2._answers import User


def base_handler(mode: Mode) -> OpenAIHandlerBase:
    handler = OpenAIToolsHandler()
    handler.mode = mode
    return handler


@pytest.mark.parametrize("shape", [SimpleNamespace, dict])
def test_text_retry_keeps_native_items(shape):
    item = {"type": "reasoning", "encrypted_content": "replay"}
    retry = handlers._reask_response_text({}, shape(output=[item]), ValueError("invalid"))
    assert retry["messages"][:-1] == [item]


@pytest.mark.parametrize("shape", [SimpleNamespace, dict])
def test_responses_tool_filter_accepts_legacy_items_and_formats_missing_details(shape):
    legacy_call = shape(arguments='{"name":"Ada"}')
    output = [shape(), shape(type="message", content="hello"), legacy_call]
    assert handlers._filter_responses_tool_calls(output) == [legacy_call]
    assert OpenAIResponsesToolsHandler().parse_response(shape(output=output), User) == User(name="Ada")
    assert handlers._format_responses_tool_call_details(legacy_call) == ""
    private = shape(type="function_call", name="search", arguments="private")
    conflict = {"text": {"format": {"name": "User"}}, "tools": [{"name": "search"}]}
    assert "private" not in repr(reask_responses_tools(conflict, shape(output=[private]), ValueError()))
    assert not handlers._filter_responses_tool_calls([private, legacy_call])
    assert not handlers._filter_responses_tool_calls([legacy_call] * 2)
    unknown = {"tools": [{"type": "web_search"}, {"type": "function"}]}
    builtin = {"tools": [shape(type="web_search")]}
    for declared in (unknown, builtin, {"tools": [shape(name="search")]}):
        ambiguous = shape(output=[legacy_call], **declared)
        with pytest.raises(ResponseParsingError):
            OpenAIResponsesToolsHandler().parse_response(ambiguous, User)
        assert "Ada" not in repr(reask_responses_tools({}, ambiguous, ValueError("ambiguous")))
    for request in (unknown, builtin, {**conflict, **builtin}):
        assert "Ada" not in repr(reask_responses_tools(request, shape(output=[legacy_call]), ValueError()))


@pytest.mark.parametrize("retry", [reask_tools, reask_default, handlers.reask_md_json])
@given(st.text(max_size=80))
def test_missing_or_malformed_chat_messages_still_receive_feedback(retry, detail):
    """bf9421b1, 1b6d8253, 8ee9c5d1. Preserve the correction on replies without choices."""
    broken = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=detail))])
    valid = chat_completion(content=detail)
    original = {"messages": turn("extract")}
    replay = [{"role": "assistant", "content": detail}]
    for reply, expected in ((broken, replay), (valid, replay), (iter(()), []), (None, [])):
        *history, feedback = retry(original, reply, ValueError("bad answer"))["messages"]
        assert original["messages"] == turn("extract")
        assert history == original["messages"] + expected
        assert feedback["role"] == "user"
        assert "bad answer" in feedback["content"]
        assert "errorsexceptions" not in feedback["content"]


@pytest.mark.parametrize("shape", [SimpleNamespace, dict])
@pytest.mark.parametrize("options", [{}, {"tools": [{"type": "function", "name": "User"}]}])
def test_responses_reask_uses_legacy_arguments_without_inventing_call_details(shape, options):
    response = shape(output=[shape(arguments='{"name": 3}')])
    result = reask_responses_tools(dict(messages=[], **options), response, ValueError("name must be a string"))
    assert result["messages"] == turn(
        'Validation Error found:\nname must be a string\nRecall the function correctly, fix the errors with {"name": 3}'
    )


@pytest.mark.parametrize("mode", [Mode.FUNCTIONS, Mode.TOOLS])
async def test_legacy_function_call_deltas(mode, asynchronous):
    document = '{"name":"Ada"}'
    delta = chat_chunk({"function_call": {"name": "User", "arguments": document}})
    events = [SimpleNamespace(choices=[]), chat_chunk({}), delta]
    assert await collect_chunks(base_handler(mode), events, asynchronous) == [document]


@pytest.mark.parametrize(
    "mode,delta",
    [
        (Mode.FUNCTIONS, {"function_call": {"name": "User", "arguments": ""}}),
        (Mode.JSON, {"content": ""}),
        (Mode.TOOLS, {"tool_calls": []}),
        (Mode.TOOLS, {"tool_calls": [{"index": 0, "function": {"name": "User", "arguments": None}}]}),
        (Mode.COHERE_JSON_SCHEMA, {"content": "{}"}),
    ],
)
async def test_empty_or_unsupported_deltas_are_ignored(mode, delta, asynchronous):
    assert await collect_chunks(base_handler(mode), [chat_chunk(delta)], asynchronous) == []


def untyped_tool(arguments):
    call = SimpleNamespace(function=SimpleNamespace(arguments=arguments))
    message = SimpleNamespace(refusal=None, tool_calls=[call])
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@given(arguments=st.one_of(st.lists(st.text()), st.dictionaries(st.text(), st.integers())))
def test_tool_arguments_may_already_be_decoded(arguments):
    text = OpenAIToolsHandler()._extract_tool_call_json(untyped_tool(arguments))
    assert json.loads(text) == arguments


def test_legacy_function_arguments_are_preserved():
    reply = chat_completion(function_call=("User", '{"name":"Ada"}'))
    assert OpenAIToolsHandler()._extract_tool_call_json(reply) == '{"name":"Ada"}'


@pytest.mark.parametrize(
    "reply,error,reason",
    [
        (chat_completion(refusal="policy"), AssertionError, "due to policy"),
        (untyped_tool(None), ResponseParsingError, "Tool call arguments missing"),
        (untyped_tool(object()), ResponseParsingError, "must be JSON-serializable"),
        (chat_completion(tool_calls=[]), ResponseParsingError, "No tool calls or function call found"),
    ],
)
def test_malformed_tool_calls(reply, error, reason):
    with pytest.raises(error, match=reason):
        OpenAIToolsHandler()._extract_tool_call_json(reply)


def test_responses_tools_fall_back_to_chat_when_no_output_call_matches():
    handler = OpenAIResponsesToolsHandler()
    prepared, request = handler.prepare_request(User, {"max_tokens": 64})
    assert prepared is not None
    assert prepared.model_fields["name"].annotation is str
    assert request["max_output_tokens"] == 64
    assert "max_tokens" not in request
    chat = chat_completion(tool_calls=[tool_call("User", {"name": "Ada"})])
    text = ResponseOutputText(annotations=[], text="No output", type="output_text")
    message = ResponseOutputMessage(id="msg", role="assistant", status="completed", type="message", content=[text])
    for fields in ({}, {"output": []}, {"output": [message]}):
        reply = chat.model_copy(update=fields)
        parsed = handler.parse_response(reply, prepared, validation_context={"source": "fallback"}, strict=True)
        assert parsed.model_dump() == {"name": "Ada"}
        assert parsed._raw_response is reply


def test_responses_tools_skips_an_empty_call_and_parses_the_next_call(caplog: pytest.LogCaptureFixture) -> None:
    empty = ResponseFunctionToolCall(arguments="", call_id="call_empty", name="User", type="function_call")
    valid = empty.model_copy(update={"arguments": '{"name":"Ada"}', "call_id": "call_valid"})
    response = SimpleNamespace(output=[empty, valid])

    with caplog.at_level("WARNING", logger="instructor"):
        parsed = OpenAIResponsesToolsHandler().parse_response(response, User)

    assert parsed == User(name="Ada")
    assert parsed._raw_response is response
    assert len(caplog.records) == 1
    assert "tool 'User' returned empty arguments" in caplog.records[0].message


@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-5.4-pro"])
@pytest.mark.parametrize(
    "envelope,call,stub",
    [(Response.model_construct, ResponseFunctionToolCall.model_construct, SimpleNamespace), (dict, dict, dict)],
    ids=["sdk", "wire"],
)
@given(st.lists(st.sampled_from(("reasoning", "message", "function_call"))), st.text(max_size=50))
def test_responses_tools_selects_only_the_response_model_function(model, envelope, call, stub, kinds, name):
    """9eca15c0, e3d7d5c2, cd698be4, ccd3629a. Ignore caller tools when parsing and correcting replies."""
    handler = OpenAIResponsesToolsHandler()
    tools = [{"type": "function", "name": "search"}]
    _, request = handler.prepare_request(User, {"model": model, "tools": tools})
    assert request["tools"][:-1] == tools == [{"type": "function", "name": "search"}]
    assert "tool_choice" not in request
    private = '{"name":"private query"}'
    foreign = [stub(type=k, name="search", arguments=private) for k in kinds]
    side = call(type="function_call", call_id="side", arguments=private)
    target = dict(type="function_call", call_id="target", name="User")
    result = User(name=name)
    payload = result.model_dump_json()
    response = envelope(tools=request["tools"], output=[*foreign, side, call(**target, arguments=payload)])
    parsed = handler.parse_response(response, User)
    assert parsed == result
    assert parsed._raw_response is response
    assert handler.parse_response(stub(output=foreign, output_text=payload), User) == result
    with pytest.raises(ResponseParsingError):
        handler.parse_response(stub(output=foreign), User)
    with pytest.raises(ResponseParsingError):
        handler.parse_response(envelope(tools=request["tools"], output=[side]), User)
    mixed = [*foreign, side, call(**target, arguments="{}")]
    for invalid, matched in ((foreign, False), ([side], False), (mixed, True)):
        correction = reask_responses_tools(request, envelope(output=invalid), ValueError("missing name"))
        assert "private query" not in repr(correction)
        (feedback,) = correction["messages"]
        detail = feedback["content"]
        assert feedback["role"] == "user"
        assert all(fragment in detail for fragment in ("missing name", "User"))
        assert ("empty arguments" in detail) == matched
        assert ("id=target" in detail) == matched
        assert "id=side" not in detail
        assert request["messages"] == []


def added(index, item):
    return ResponseOutputItemAddedEvent(
        type="response.output_item.added", output_index=index, sequence_number=index * 2, item=item
    )


def text_events(index, phase, value):
    message = ResponseOutputMessage(
        id=f"msg-{index}", type="message", role="assistant", status="in_progress", content=[], phase=phase
    )
    yield added(index, message)
    yield ResponseTextDeltaEvent(
        type="response.output_text.delta",
        item_id=message.id,
        output_index=index,
        content_index=0,
        sequence_number=index * 2 + 1,
        delta=value,
        logprobs=[],
    )


@pytest.mark.parametrize("text_result", [False, True])
async def test_responses_streams_only_the_structured_result(text_result, asynchronous):
    model = Partial[User]

    def call(index, name, args):
        item = ResponseFunctionToolCall(type="function_call", name=name, call_id=name, arguments="")
        yield added(index, item)
        yield response_deltas(name, args)[0].model_copy(
            update={"output_index": index, "sequence_number": 2 * index + 1}
        )

    answer = '{"name":"Ada"}'
    events = [
        *call(0, "search", '{"name":"wrong"}'),
        *text_events(1, "commentary", 'Checking {"name":"draft"} first.'),
        *(text_events(2, "final_answer", answer) if text_result else call(2, model.__name__, answer)),
        *call(3, model.__name__, '{"name":"ignored"}'),
    ]
    result = await parse_stream(OpenAIResponsesToolsHandler(), model, events, asynchronous, stream=True)
    assert result == [User(name="Ada")]
