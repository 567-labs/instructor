from __future__ import annotations

import json
from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any, Union

import pytest
from hypothesis import given, strategies as st
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputItemAddedEvent,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseTextDeltaEvent,
)
from pydantic import BaseModel

from instructor.v2.core.errors import ConfigurationError, IncompleteOutputException, ResponseParsingError
from instructor.v2.core.mode import Mode
from instructor.v2.dsl.iterable import IterableModel
from instructor.v2.dsl.parallel import ParallelBase
from instructor.v2.dsl.partial import Partial
from instructor.v2.providers.openai import handlers
from instructor.v2.providers.openai.handlers import (
    OpenAIHandlerBase,
    OpenAIJSONHandler,
    OpenAIJSONSchemaHandler,
    OpenAIMDJSONHandler,
    OpenAIParallelToolsHandler,
    OpenAIResponsesToolsHandler,
    OpenAIToolsHandler,
    reask_default,
    reask_responses_tools,
    reask_tools,
)
from tests.coverage._openai import chat_chunk, chat_completion, response_deltas, tool_call
from tests.coverage._streams import collect_chunks, parse_stream, partition
from tests.v2._answers import User


class Search(BaseModel):
    query: str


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


@given(st.lists(st.sampled_from(("User", "Search")), min_size=1, max_size=12))
def test_every_assistant_tool_call_receives_its_own_ordered_result(names):
    """ad046fbc, a5ea6e5c. Retry history and media conversion preserve every tool call."""
    calls = [tool_call(name, {"name": i}, f"call_{i}") for i, name in enumerate(names)]
    response = chat_completion(tool_calls=calls)
    assistant, *replies = OpenAIToolsHandler().handle_reask({}, response, ValueError("invalid fields"))["messages"]
    assert assistant == {"role": "assistant", "content": "", "tool_calls": [call.model_dump() for call in calls]}
    converted = OpenAIToolsHandler().convert_messages([assistant, *replies], autodetect_images=True)
    assert converted[0]["tool_calls"] == assistant["tool_calls"] and converted[1:] == replies
    hint = "Validation Error found:\ninvalid fields\nRecall the function correctly, fix the errors"
    assert replies == [{"role": "tool", "tool_call_id": c.id, "name": c.function.name, "content": hint} for c in calls]


@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-5.4-pro"])
@given(st.lists(st.sampled_from(("reasoning", "message", "function_call"))), st.booleans())
def test_responses_reasks_never_blame_unrelated_tools(model, kinds, target):
    """cd698be4, ccd3629a, e3d7d5c2. Empty or foreign-only output still requires structured feedback."""
    tools = [{"type": "function", "name": "search"}]
    _, request = OpenAIResponsesToolsHandler().prepare_request(User, {"model": model, "tools": tools})
    assert request["tools"][:-1] == tools and len(tools) == 1
    assert "tool_choice" not in request
    output = [SimpleNamespace(type=k, name="search", arguments="private query") for k in kinds]
    if target:
        output.append(SimpleNamespace(type="function_call", name="User", arguments="{}", call_id="c1"))
    retry = reask_responses_tools(request, SimpleNamespace(output=output), ValueError("missing name"))
    (feedback,) = retry["messages"]
    assert feedback["role"] == "user" and "missing name" in feedback["content"]
    assert "User" in feedback["content"] and "private query" not in feedback["content"]
    assert ("empty arguments" in feedback["content"]) == target
    assert request["messages"] == []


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


def test_streaming_flags_ignore_none_non_classes_and_non_streaming_models() -> None:
    handler = OpenAIToolsHandler()
    iterable_user = IterableModel(User)

    handler.mark_streaming_model(None, True)
    handler.mark_streaming_model(iterable_user, False)
    handler.mark_streaming_model(User, True)

    assert handler._consume_streaming_flag(None) is False
    assert handler._consume_streaming_flag(ParallelBase(User)) is False
    assert handler._consume_streaming_flag(iterable_user) is False


def _tool_delta(arguments):
    return {"tool_calls": [{"index": 0, "function": {"name": "User", "arguments": arguments}}]}


@pytest.mark.parametrize("mode", [Mode.FUNCTIONS, Mode.JSON, Mode.JSON_SCHEMA, Mode.TOOLS, Mode.MD_JSON])
async def test_chat_stream_skips_incomplete_deltas(mode, asynchronous):
    document = '{"name":"Ada"}'
    if mode is Mode.FUNCTIONS:
        delta = {"function_call": {"name": "User", "arguments": document}}
    elif mode is Mode.TOOLS:
        delta = _tool_delta(document)
    else:
        delta = {"content": f"Result:\n```json\n{document}\n```" if mode is Mode.MD_JSON else document}
    events = [SimpleNamespace(choices=[]), chat_chunk({}), chat_chunk(delta)]
    result = await collect_chunks(base_handler(mode), events, asynchronous)
    assert "".join(result) == document
    if mode is not Mode.MD_JSON:
        assert result == [document]


async def test_responses_skips_unknown_events(asynchronous):
    events = [SimpleNamespace(type="response.output_text.delta"), *response_deltas("fc_1", "{}")]
    assert await collect_chunks(base_handler(Mode.RESPONSES_TOOLS), events, asynchronous) == ["{}"]


@pytest.mark.parametrize(
    "mode,delta",
    [
        (Mode.FUNCTIONS, {"function_call": {"name": "User", "arguments": ""}}),
        (Mode.JSON, {"content": ""}),
        (Mode.TOOLS, {"tool_calls": []}),
        (Mode.TOOLS, _tool_delta(None)),
        (Mode.COHERE_JSON_SCHEMA, {"content": "{}"}),
    ],
)
async def test_empty_or_unsupported_deltas_are_ignored(mode, delta, asynchronous):
    assert await collect_chunks(base_handler(mode), [chat_chunk(delta)], asynchronous) == []


@pytest.mark.parametrize("has_signature", [True, False])
def test_mode_is_passed_only_to_an_inspectable_override(monkeypatch, has_signature):
    response = [chat_chunk({"content": '{"name":"Ada"}'})]

    class StreamingUser(BaseModel):
        @classmethod
        def from_streaming_response(cls, events, *, stream_extractor, mode=None, **kwargs):
            assert events is response
            assert mode is (Mode.JSON if has_signature else None)
            assert kwargs == {"context": {"source": "chat"}, "strict": True}
            yield User.model_validate_json(next(stream_extractor(events)))

    def opaque(*_args):
        raise ValueError("extension method has no signature")

    if not has_signature:
        monkeypatch.setattr(handlers.inspect, "signature", opaque)
    result = base_handler(Mode.JSON)._parse_streaming_response(
        StreamingUser, response, validation_context={"source": "chat"}, strict=True
    )
    assert result == [User(name="Ada")]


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


@pytest.mark.parametrize("handler", [OpenAIToolsHandler(), OpenAIParallelToolsHandler()])
def test_union_tools_accept_multiple_calls_and_reject_unknown_names(handler):
    model = Iterable[Union[User, Search]]
    assert handler.prepare_request(None, {"messages": []}) == (None, {"messages": []})
    prepared, request = handler.prepare_request(model, {"messages": []})
    if isinstance(handler, OpenAIParallelToolsHandler):
        with pytest.raises(ConfigurationError, match="stream=True is not supported"):
            handler.prepare_request(model, {"stream": True})
        assert isinstance(prepared, ParallelBase) and prepared.registry == {"User": User, "Search": Search}
        with pytest.raises(ResponseParsingError, match="No tool calls in response"):
            handler.parse_response(chat_completion(tool_calls=[]), model)
    else:
        assert prepared is model
    assert request["tool_choice"] == "auto"
    assert {tool["function"]["name"] for tool in request["tools"]} == {"User", "Search"}
    valid = [User(name="Ada"), Search(query="python")]
    calls = [tool_call(type(value).__name__, value.model_dump(), str(i)) for i, value in enumerate(valid)]
    result = handler.parse_response(
        chat_completion(tool_calls=calls), model, validation_context={"source": "parallel"}, strict=True
    )
    assert list(result) == valid
    with pytest.raises(ResponseParsingError, match="Unrelated"):
        list(handler.parse_response(chat_completion(tool_calls=[tool_call("Unrelated", "{}")]), model))


@pytest.mark.parametrize(
    "handler",
    [
        OpenAIToolsHandler(),
        OpenAIParallelToolsHandler(),
        OpenAIJSONSchemaHandler(),
        OpenAIJSONHandler(),
        OpenAIMDJSONHandler(),
    ],
)
def test_empty_or_truncated_completion_preserves_error_details(handler):
    model = Iterable[Union[User, Search]] if handler.mode == Mode.PARALLEL_TOOLS else User
    reply = chat_completion(tool_calls=[tool_call("User", {"name": "Ada"})], finish_reason="length")
    with pytest.raises(IncompleteOutputException) as limit:
        handler.parse_response(reply, model)
    assert limit.value.last_completion is reply
    for choices, missing in [([], "choices"), ([SimpleNamespace(message=None)], "message")]:
        raw = SimpleNamespace(choices=choices)
        with pytest.raises(ResponseParsingError, match=f"No {missing} in OpenAI response") as error:
            handler.parse_response(raw, model)
        assert error.value.raw_response is raw and error.value.mode == handler.mode.value


@pytest.mark.parametrize("handler", [OpenAIJSONHandler(), OpenAIMDJSONHandler()])
def test_json_prompt_handlers_extend_list_system_content_and_create_system_message(handler: OpenAIHandlerBase) -> None:
    list_messages = [{"role": "system", "content": [{"type": "text", "text": "Extract users."}]}]
    string_messages = [{"role": "system", "content": "Extract users."}]

    _, with_list = handler.prepare_request(User, {"messages": list_messages})
    _, with_string = handler.prepare_request(User, {"messages": string_messages})
    _, without_messages = handler.prepare_request(User, {"messages": []})

    assert "Extract users." in with_list["messages"][0]["content"][0]["text"]
    assert "json_schema" in with_list["messages"][0]["content"][0]["text"]
    assert "Extract users." in with_string["messages"][0]["content"]
    assert "json_schema" in with_string["messages"][0]["content"]
    assert without_messages["messages"][0]["role"] == "system"
    assert "User" in without_messages["messages"][0]["content"]
    if isinstance(handler, OpenAIMDJSONHandler):
        assert "```json codeblock" in with_list["messages"][-1]["content"][0]["text"]


@pytest.mark.parametrize("handler", [OpenAIJSONHandler(), OpenAIMDJSONHandler(), OpenAIJSONSchemaHandler()])
@given(many=st.booleans(), cuts=st.lists(st.integers(0, 55), max_size=7))
async def test_stream_parser_consumes_request_marker(handler, asynchronous, many, cuts):
    """aa0db2ae. The prepared schema owns the legacy stream marker for any split."""
    model = IterableModel(User) if many else Partial[User]
    content = '{"tasks":[{"name":"Ada"}]}' if many else '{"name":"Ada"}'
    if handler.mode is Mode.MD_JSON:
        content = f"```json\n{content}\n```"
    model, options = handler.prepare_request(model, {"stream": True})
    assert options["stream"] is True
    chunks = [chat_chunk({"content": part}) for part in partition(content, cuts)]
    result = await parse_stream(handler, model, chunks, asynchronous)
    assert result[-1] == User(name="Ada")
    assert not many or len(result) == 1
    assert not handler._consume_streaming_flag(model)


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


@given(st.lists(st.sampled_from(("reasoning", "message", "function_call"))), st.text(max_size=50))
def test_responses_tools_selects_only_the_response_model_function(kinds, name):
    """9eca15c0, e3d7d5c2. Ignore reasoning and caller tools preceding the answer."""
    handler = OpenAIResponsesToolsHandler()
    foreign = [SimpleNamespace(type=k, name="search", arguments='{"name":"wrong"}') for k in kinds]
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


@pytest.mark.parametrize("text_result", [False, True])
async def test_responses_streams_only_the_structured_result(text_result: bool, asynchronous: bool) -> None:
    model = Partial[User]
    events: list[Any] = [
        ResponseOutputItemAddedEvent(
            type="response.output_item.added",
            output_index=0,
            sequence_number=0,
            item=ResponseFunctionToolCall(type="function_call", name="search", call_id="foreign", arguments=""),
        ),
        *response_deltas("foreign", '{"name":"wrong"}'),
    ]
    if text_result:
        events.append(
            ResponseTextDeltaEvent(
                type="response.output_text.delta",
                content_index=0,
                delta='{"name":"Ada"}',
                item_id="message",
                logprobs=[],
                output_index=1,
                sequence_number=2,
            )
        )
    else:
        events.append(
            ResponseOutputItemAddedEvent(
                type="response.output_item.added",
                output_index=1,
                sequence_number=2,
                item=ResponseFunctionToolCall(
                    type="function_call", name=model.__name__, call_id="target", arguments=""
                ),
            )
        )
        events.append(response_deltas("target", '{"name":"Ada"}')[0].model_copy(update={"output_index": 1}))
    # A later output item must not be concatenated to the selected JSON.
    events.append(response_deltas("other", '{"name":"ignored"}')[0].model_copy(update={"output_index": 2}))
    handler = OpenAIResponsesToolsHandler()
    assert await parse_stream(handler, model, events, asynchronous, stream=True) == [User(name="Ada")]


async def test_responses_tools_streams_iterable_and_partial_models(asynchronous):
    handler = OpenAIResponsesToolsHandler()
    tasks = response_deltas("fc_iterable", '{"tasks":[', '{"name":"Ada"}]}')
    parts = response_deltas("fc_partial", '{"name":', '"Ada"}')
    rows = await parse_stream(handler, IterableModel(User), tasks, asynchronous, stream=True)
    snapshots = await parse_stream(handler, Partial[User], parts, asynchronous, stream=True)
    assert rows == [snapshots[-1]] == [User(name="Ada")]
