"""A valid schema alone does not identify which tool produced a result."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel, ConfigDict, ValidationError

from instructor import Mode, Provider, patch
from instructor.batch import BatchJob
from instructor.v2.core.errors import IncompleteOutputException, InstructorRetryException, ResponseParsingError
from instructor.v2.core.registry import mode_registry
from instructor.v2.core.tools import submitted_tool
from instructor.v2.dsl.partial import Partial
from tests.coverage._batch import blocks, chat
from tests.coverage._openai import chat_chunk, chat_completion, tool_call
from tests.coverage._streams import chat_events, collect_items, mock_call, parse_stream, resolve, stream_source
from tests.v2._answers import sdk_response


class Amount(BaseModel):
    model_config = ConfigDict(title="Total")
    cents: int


@pytest.mark.parametrize(
    "provider,target,error",
    [
        (Provider.OPENAI, "Total", ResponseParsingError),
        (Provider.MISTRAL, "Total", ResponseParsingError),
        (Provider.WRITER, "Total", ResponseParsingError),
        (Provider.ANTHROPIC, "Total", ValidationError),
        (Provider.XAI, "Amount", ResponseParsingError),
        (Provider.GENAI, "Amount", ResponseParsingError),
        (Provider.BEDROCK, "Amount", ResponseParsingError),
    ],
)
@given(values=st.lists(st.integers(), min_size=1, max_size=6, unique=True), pos=st.integers(0, 7))
def test_exactly_one_requested_tool(provider, target, error, values, pos):
    handler = mode_registry.get_handlers(provider, Mode.TOOLS)
    pos %= len(values)
    calls = [("Unrelated", {"cents": v}) for v in values]

    def parse():
        return handler.response_parser(sdk_response(provider, calls), Amount)

    with pytest.raises(error):
        parse()
    calls[pos] = target, {"cents": values[pos]}
    assert parse().cents == values[pos]
    calls.append((target, {"cents": 0}))
    with pytest.raises(error):
        parse()


def test_absent_optional_fields_on_compatible_clients_are_not_refusals():
    handler = mode_registry.get_handlers(Provider.OPENAI, Mode.JSON)
    missing = object()
    reply = SimpleNamespace(content='{"cents":12}', refusal=missing)
    assert handler.response_parser(SimpleNamespace(choices=[SimpleNamespace(message=reply)]), Amount).cents == 12


def test_dynamic_name_is_bound_to_the_actual_request():
    name = "First"

    class Dynamic(Amount):
        model_config = ConfigDict(json_schema_extra=lambda s: s.update(title=name))

    def reply(**request):
        nonlocal name
        declared = request["tools"][0]["function"]["name"]
        name = "Second"
        return chat_completion(tool_calls=[tool_call(declared, {"cents": 10})])

    create: Any = patch(create=reply)
    assert create(response_model=Dynamic, messages=[]).cents == 10


def rename_tool(request, name):
    """Edit the declaration and its forced choice together, as a request hook would."""
    if config := request.get("config"):
        config.tool_config.function_calling_config.allowed_function_names = [name]
        config.tools[0].function_declarations[0].name = name
        return config.tools
    if config := request.get("toolConfig"):
        config["toolChoice"]["tool"]["name"] = config["tools"][0]["toolSpec"]["name"] = name
        return config["tools"]
    choice, spec = request["tool_choice"], request["tools"][0]
    choice.get("function", choice)["name"] = spec.get("function", spec)["name"] = name
    return request["tools"]


NATIVE_TOOLS = [Provider.OPENAI, Provider.OPENROUTER, Provider.ANTHROPIC, Provider.GENAI]


@pytest.mark.parametrize("provider", [*NATIVE_TOOLS, Provider.BEDROCK])
@given(name=st.text(alphabet="abc", min_size=1, max_size=12))
def test_retry_selects_the_declaration_submitted_after_request_hooks(provider, name):
    """41c4636d. The default patched call allows a single correction."""
    from instructor.v2.core.hooks import Hooks

    hooks = Hooks()
    sent = []
    names = iter(("before", name))

    def reply(**request):
        sent.append(submitted_tool(request))
        return sdk_response(provider, [(name, {"cents": len(sent)})])

    hooks.on("completion:kwargs", lambda **r: rename_tool(r, next(names)))
    create: Any = patch(create=reply, provider=provider)
    assert create(response_model=Amount, messages=[], hooks=hooks).cents == 2
    assert sent == ["before", name]


@pytest.mark.parametrize("shape", [SimpleNamespace, dict])
@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-5.4-pro"])
def test_responses_match_the_submitted_function_even_when_the_reply_omits_declarations(shape, model):
    from instructor.v2.core.hooks import Hooks

    hooks = Hooks()

    def rename(**request):
        functions = request["tools"]
        target = next(tool for tool in functions if tool["name"] != "search")
        target["name"] = "Renamed"
        functions.reverse()

    hooks.on("completion:kwargs", rename)
    anonymous = shape(type="function_call", arguments='{"cents":777}')
    valid = shape(type="function_call", name="Renamed", arguments='{"cents":42}')
    send = Mock(side_effect=[shape(output=[anonymous]), shape(output=[valid])])
    create: Any = patch(create=send, mode=Mode.RESPONSES_TOOLS)
    handler = mode_registry.get_handlers(Provider.OPENAI, Mode.RESPONSES_TOOLS)
    _, prior = handler.request_handler(Amount, {})
    caller = prior["tools"]
    caller[0]["name"] = "search"
    result = create(response_model=Amount, messages=[], model=model, tools=caller, hooks=hooks)
    assert result.cents == 42
    assert send.call_count == 2
    feedback = send.call_args.kwargs["messages"][-1]["content"]
    assert "Renamed" in feedback
    assert "777" not in feedback


@pytest.mark.parametrize("provider", NATIVE_TOOLS)
def test_mixed_tools_require_the_submitted_name_on_samples_and_streams(provider):
    from instructor.v2.core.hooks import Hooks

    _, other = mode_registry.get_handlers(provider, Mode.TOOLS).request_handler(Amount, {})
    original = submitted_tool(other)
    assert original
    [caller] = rename_tool(other, original)
    hooks = Hooks()
    hooks.on("completion:kwargs", lambda **r: rename_tool(r, "Renamed").insert(0, caller))
    mixed = sdk_response(provider, [(original, {"cents": 7}), ("Renamed", {"cents": 42})])
    raw = sdk_response(provider, [("", {"cents": 7})])
    events = [raw] if provider == Provider.GENAI else chat_events(provider, Mode.TOOLS, "", ['{"cents":7}'])
    create: Any = patch(create=Mock(side_effect=[mixed, raw, events]), provider=provider)
    assert create(response_model=Amount, messages=[], hooks=hooks, max_retries=0).cents == 42
    with pytest.raises(InstructorRetryException):
        create(response_model=Amount, messages=[], hooks=hooks, max_retries=0)
    with pytest.raises(IncompleteOutputException):
        list(create(response_model=Partial[Amount], messages=[], hooks=hooks, stream=True))


async def test_responses_stream_needs_identity_when_caller_tools_are_present(asynchronous):
    def start(index, name):
        return SimpleNamespace(
            type="response.output_item.added", output_index=index, item=SimpleNamespace(type="function_call", name=name)
        )

    def args(index):
        return SimpleNamespace(
            type="response.function_call_arguments.delta", output_index=index, delta=json.dumps({"cents": index})
        )

    events = [args(0), start(1, None), args(1), start(2, Partial[Amount].__name__), args(2)]
    send = mock_call(asynchronous, return_value=stream_source(events, asynchronous))
    create: Any = patch(create=send, mode=Mode.RESPONSES_TOOLS)
    reply = create(response_model=Partial[Amount], messages=[], stream=True, tools=[{"type": "web_search"}])
    snapshots = await collect_items(await resolve(reply, asynchronous), asynchronous)
    assert {item.cents for item in snapshots} == {2}


def test_foreign_tool_is_retried_but_refusals_are_terminal():
    reply = Mock(
        side_effect=[
            chat_completion(tool_calls=[tool_call("Foreign", {"cents": 1})]),
            chat_completion(tool_calls=[tool_call("Total", {"cents": 2})]),
            chat_completion(content='{"cents":3}', finish_reason="content_filter"),
        ]
    )

    create: Any = patch(create=reply)
    assert create(response_model=Amount, messages=[]).cents == 2
    assert "Total" in reply.call_args.kwargs["messages"][-1]["content"]
    with pytest.raises(IncompleteOutputException):
        create(response_model=Amount, messages=[])
    assert reply.call_count == 3


@given(value=st.integers(), cut=st.integers(0, 50))
async def test_chat_stream_tracks_the_declaration_after_names_disappear(asynchronous, value, cut):
    from instructor.v2.providers.openai.handlers import OpenAIToolsHandler

    body = json.dumps({"cents": value})

    def parts(name, data, index):
        return dict(index=index, type="function", function=dict(name=name, arguments=data))

    events = [
        chat_chunk({"tool_calls": [parts("Other", None, 0), parts("Total", body[:cut], 1)]}),
        chat_chunk({"tool_calls": [parts(None, body[cut:], 1), parts(None, '{"cents":77}', 0)]}),
    ]
    snapshots = await parse_stream(
        OpenAIToolsHandler(), Partial[Amount], events, asynchronous, tool_name="Total", stream=True
    )
    assert snapshots[-1].cents == value


@pytest.mark.parametrize("calls", [[(1, "Other")], [(0, "A"), (1, "A")], [(0, "A"), (0, "B")]])
def test_ambiguous_stream_identity_is_an_error(calls):
    from instructor.v2.providers.openai.handlers import OpenAIToolsHandler

    events = [chat_chunk({"tool_calls": [dict(index=i, function={"name": name})]}) for i, name in calls]
    with pytest.raises(IncompleteOutputException):
        list(OpenAIToolsHandler().extract_streaming_json(events, "A", single_model=True))


def test_anthropic_stream_tracks_block_type_and_index():
    from instructor.v2.providers.anthropic.handlers import AnthropicToolsHandler
    from tests.coverage._anthropic import tool

    events = [
        SimpleNamespace(type="content_block_start", index=n, content_block=block)
        for n, block in enumerate([SimpleNamespace(type="thinking"), tool("Bad", {}), tool("Total", {})])
    ]
    events.extend(SimpleNamespace(index=i, delta=SimpleNamespace(partial_json=str(i))) for i in [2, 1])
    parser = AnthropicToolsHandler().extract_streaming_json
    assert list(parser(events, response_tool_name="Total")) == ["2"]
    with pytest.raises(IncompleteOutputException):
        list(parser([SimpleNamespace(delta=SimpleNamespace(stop_reason="refusal"))]))


@given(cents=st.integers())
def test_legacy_batch_uses_declared_tool_names(cents):
    data = {"cents": cents}
    foreign = dict(type="tool_use", name="Other", input={"cents": cents + 1})
    called = dict(type="tool_use", name="Amount", input=data)
    raw = [
        blocks(foreign, called),
        blocks(foreign, dict(called, name="extract_data")),
        chat(tool_calls=[{"type": "custom"}, tool_call("Amount", data).model_dump()]),
        blocks(foreign),
        blocks(called, called),
        chat(content=json.dumps(data), refusal="blocked"),
    ]
    good, bad = BatchJob.parse_from_string("\n".join(map(json.dumps, raw)), Amount)
    assert good == [Amount(cents=cents)] * 3 and bad == raw[3:]


def test_responses_does_not_confuse_unidentified_and_named_calls():
    from instructor.v2.providers.openai.handlers import OpenAIResponsesToolsHandler

    handler = OpenAIResponsesToolsHandler()
    unnamed = SimpleNamespace(type="function_call", arguments='{"cents":7}')
    call = SimpleNamespace(type="function_call", name="Amount", arguments='{"cents":9}')
    custom = SimpleNamespace(type="custom_tool_call", name="Amount", input="opaque")
    assert handler.parse_response(SimpleNamespace(output=[custom, unnamed, call]), Amount).cents == 9
    events = [
        SimpleNamespace(type="response.output_item.added", output_index=0, item=SimpleNamespace()),
        SimpleNamespace(type="response.output_item.added", output_index=0, item=call),
        SimpleNamespace(type="response.output_text.delta", output_index=0, delta="unrelated"),
        SimpleNamespace(type="response.function_call_arguments.delta", output_index=0, delta=call.arguments),
        SimpleNamespace(type="response.output_text.delta", output_index=0, delta="unrelated"),
    ]
    assert list(handler.extract_streaming_json(events, "Amount")) == [call.arguments]
    with pytest.raises(IncompleteOutputException):
        list(handler.extract_streaming_json(events, "Other"))


def test_bedrock_rejects_ambiguous_or_blocked_output():
    block = {"toolUse": {"name": "Amount", "input": {"cents": 2}}}
    bedrock = mode_registry.get_handlers(Provider.BEDROCK, Mode.TOOLS)
    with pytest.raises(ResponseParsingError, match="single call"):
        bedrock.response_parser({"output": {"message": {"content": [block, block]}}}, Amount)
    with pytest.raises(IncompleteOutputException, match="guardrail"):
        bedrock.response_parser({"stopReason": "guardrail_intervened"}, Amount)


@pytest.mark.parametrize("provider", [Provider.OPENAI, Provider.MISTRAL, Provider.WRITER])
@pytest.mark.parametrize("mode,parallel", [(Mode.TOOLS, False), (Mode.TOOLS, True), (Mode.MD_JSON, False)])
@given(value=st.integers(), target=st.booleans())
def test_chat_replays_only_declared_calls_and_pairs_every_reply(provider, mode, parallel, value, target):
    """A validation retry must never claim a foreign tool ran."""
    calls = [tool_call("Search", {"cents": value}, "other")]
    if target:
        calls.append(tool_call("Total", {"cents": value}, "requested"))
    raw = chat_completion(content="extract", tool_calls=calls)
    handler = mode_registry.get_handlers(provider, mode)
    _, kwargs = handler.request_handler(Amount, {"messages": []})
    if parallel:
        kwargs["tools"].append({"type": "function", "function": {"name": "Alternate"}})
    turns = handler.reask_handler(kwargs, raw, ValueError("invalid amount"))["messages"]
    sent = [call["id"] for turn in turns for call in turn.get("tool_calls", ())]
    results = [turn["tool_call_id"] for turn in turns if turn["role"] == "tool"]
    assert sent == results == (["requested"] if target and mode == Mode.TOOLS else [])
    assert "invalid amount" in turns[-1]["content"]
    assert raw.choices[0].message.tool_calls == calls
