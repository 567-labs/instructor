from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from hypothesis import given, strategies as st
from openai.types.responses import (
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
from tests.coverage._openai import chat_chunk, chat_completion, response_deltas, tool_call
from tests.coverage._streams import collect_chunks, parse_stream
from tests.v2._answers import User


def base_handler(mode: Mode) -> OpenAIHandlerBase:
    handler = OpenAIToolsHandler()
    handler.mode = mode
    return handler


def test_responses_tool_filter_accepts_legacy_items_and_formats_missing_details() -> None:
    legacy_call = SimpleNamespace(arguments='{"name":"Ada"}')
    ignored_message = SimpleNamespace(type="message", content="hello")

    assert handlers._filter_responses_tool_calls([ignored_message, legacy_call]) == [legacy_call]
    assert handlers._format_responses_tool_call_details(legacy_call) == ""


@given(st.text(max_size=80))
def test_missing_or_malformed_chat_messages_still_receive_feedback(detail):
    """bf9421b1, 1b6d8253, 8ee9c5d1. Preserve the correction on replies without choices."""
    broken = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=detail))])
    valid = chat_completion(content=detail)
    original = {"messages": [{"role": "user", "content": "extract"}]}
    for retry in (reask_tools, reask_default, handlers.reask_md_json):
        for reply in (broken, valid, iter(()), None):
            messages = retry(original, reply, ValueError("bad answer"))["messages"]
            assert messages[0] == original["messages"][0] and len(original["messages"]) == 1
            assert messages[-1]["role"] == "user" and "bad answer" in messages[-1]["content"]
            assert "errorsexceptions" not in messages[-1]["content"]
            if reply is valid or reply is broken:
                assert messages[1:-1] == [{"role": "assistant", "content": detail}]
            else:
                assert len(messages) == 2


def test_responses_reask_uses_legacy_arguments_without_inventing_call_details() -> None:
    response = SimpleNamespace(output=[SimpleNamespace(arguments='{"name": 3}')])

    result = reask_responses_tools({"messages": []}, response, ValueError("name must be a string"))

    assert result["messages"] == [
        {
            "role": "user",
            "content": (
                "Validation Error found:\nname must be a string\n"
                'Recall the function correctly, fix the errors with {"name": 3}'
            ),
        }
    ]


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
    assert prepared is not None and prepared.model_fields["name"].annotation is str
    assert request["max_output_tokens"] == 64 and "max_tokens" not in request
    chat = chat_completion(tool_calls=[tool_call("User", {"name": "Ada"})])
    message = ResponseOutputMessage(
        id="msg",
        role="assistant",
        status="completed",
        type="message",
        content=[ResponseOutputText(annotations=[], text="No output", type="output_text")],
    )
    for fields in ({}, {"output": []}, {"output": [message]}):
        reply = chat.model_copy(update=fields)
        parsed = handler.parse_response(reply, prepared, validation_context={"source": "fallback"}, strict=True)
        assert parsed.model_dump() == {"name": "Ada"} and parsed._raw_response is reply


def test_responses_tools_skips_an_empty_call_and_parses_the_next_call(caplog: pytest.LogCaptureFixture) -> None:
    empty = ResponseFunctionToolCall(arguments="", call_id="call_empty", name="User", type="function_call")
    valid = ResponseFunctionToolCall(
        arguments='{"name":"Ada"}', call_id="call_valid", name="User", type="function_call"
    )
    response = SimpleNamespace(output=[empty, valid])

    with caplog.at_level("WARNING", logger="instructor"):
        parsed = OpenAIResponsesToolsHandler().parse_response(response, User)

    assert parsed == User(name="Ada")
    assert parsed._raw_response is response
    assert len(caplog.records) == 1
    assert "tool 'User' returned empty arguments" in caplog.records[0].message


@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-5.4-pro"])
@given(st.lists(st.sampled_from(("reasoning", "message", "function_call"))), st.text(max_size=50))
def test_responses_tools_selects_only_the_response_model_function(model, kinds, name):
    """9eca15c0, e3d7d5c2, cd698be4, ccd3629a. Ignore caller tools when parsing and correcting replies."""
    handler = OpenAIResponsesToolsHandler()
    tools = [{"type": "function", "name": "search"}]
    _, request = handler.prepare_request(User, {"model": model, "tools": tools})
    assert request["tools"][:-1] == tools and len(tools) == 1 and "tool_choice" not in request
    foreign = [SimpleNamespace(type=k, name="search", arguments='{"name":"private query"}') for k in kinds]
    result = User(name=name)
    target = ResponseFunctionToolCall(
        type="function_call", call_id="target", name="User", arguments=result.model_dump_json()
    )
    response = SimpleNamespace(output=[*foreign, target])
    parsed = handler.parse_response(response, User)
    assert parsed == result and parsed._raw_response is response
    text_response = SimpleNamespace(output=foreign, output_text=result.model_dump_json())
    assert handler.parse_response(text_response, User) == result
    with pytest.raises(ResponseParsingError):
        handler.parse_response(SimpleNamespace(output=foreign), User)
    for invalid in ([], [target.model_copy(update={"arguments": "{}"})]):
        reply = SimpleNamespace(output=foreign + invalid)
        (feedback,) = reask_responses_tools(request, reply, ValueError("missing name"))["messages"]
        detail = feedback["content"]
        assert feedback["role"] == "user" and "missing name" in detail and "User" in detail
        assert ("empty arguments" in detail) == bool(invalid) and "private query" not in detail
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
