"""A valid schema alone does not identify which tool produced a result."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel, ConfigDict, ValidationError

from instructor import Mode, Provider, patch
from instructor.batch import BatchJob
from instructor.v2.core.errors import IncompleteOutputException, ResponseParsingError
from instructor.v2.core.registry import mode_registry
from instructor.v2.dsl.partial import Partial
from tests.coverage._anthropic import message, tool
from tests.coverage._batch import blocks, chat
from tests.coverage._openai import chat_chunk, chat_completion, tool_call
from tests.coverage._streams import parse_stream


class Amount(BaseModel):
    model_config = ConfigDict(title="Total")
    cents: int


@pytest.mark.parametrize(
    "provider", [Provider.OPENAI, Provider.MISTRAL, Provider.WRITER, Provider.ANTHROPIC, Provider.XAI]
)
@given(values=st.lists(st.integers(), min_size=1, max_size=6, unique=True), pos=st.integers(0, 7))
def test_exactly_one_requested_tool(provider, values, pos):
    handler = mode_registry.get_handlers(provider, Mode.TOOLS)
    target = Amount.__name__ if provider is Provider.XAI else "Total"
    pos %= len(values)
    names = ["Unrelated"] * len(values)

    def parse():
        make = tool if provider is Provider.ANTHROPIC else tool_call
        calls = [make(k, {"cents": v}) for k, v in zip(names, values, strict=True)]
        if provider is Provider.ANTHROPIC:
            raw = message(*calls)
        elif provider is Provider.XAI:
            raw = SimpleNamespace(tool_calls=calls)
        else:
            raw = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=calls))])
        return handler.response_parser(raw, Amount)

    error = ValidationError if provider is Provider.ANTHROPIC else ResponseParsingError
    with pytest.raises(error):
        parse()
    names[pos] = target
    assert parse().cents == values[pos]
    names.append(target)
    values = [*values, 0]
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


@pytest.mark.parametrize("provider", [Provider.OPENAI, Provider.BEDROCK])
@given(name=st.text(alphabet="abc", min_size=1, max_size=12))
def test_retry_selects_the_declaration_submitted_after_request_hooks(provider, name):
    """41c4636d. The default patched call allows a single correction."""
    from instructor.v2.core.hooks import Hooks

    hooks = Hooks()
    names = iter(("before", name))

    def rename(**request):
        if provider is Provider.BEDROCK:
            config = request["toolConfig"]
            config["toolChoice"]["tool"]["name"] = config["tools"][0]["toolSpec"]["name"] = next(names)
        else:
            request["tool_choice"]["function"]["name"] = request["tools"][0]["function"]["name"] = next(names)

    def reply(**request):
        if provider is Provider.BEDROCK:
            declared = request["toolConfig"]["tools"][0]["toolSpec"]["name"]
            block = {"toolUse": {"name": name, "toolUseId": "id", "input": {"cents": int(declared == name)}}}
            return {"output": {"message": {"content": [block]}}}
        declared = request["tools"][0]["function"]["name"]
        return chat_completion(tool_calls=[tool_call(name, {"cents": int(declared == name)})])

    hooks.on("completion:kwargs", rename)
    create: Any = patch(create=reply, provider=provider)
    assert create(response_model=Amount, messages=[], hooks=hooks).cents == 1


def test_foreign_tool_is_retried_but_refusals_are_terminal():
    requests = []
    replies = iter(
        [
            chat_completion(tool_calls=[tool_call("Foreign", {"cents": 1})]),
            chat_completion(tool_calls=[tool_call("Total", {"cents": 2})]),
            chat_completion(content='{"cents":3}', finish_reason="content_filter"),
        ]
    )

    def reply(**request):
        requests.append(request)
        return next(replies)

    create: Any = patch(create=reply)
    assert create(response_model=Amount, messages=[]).cents == 2
    assert "Total" in requests[1]["messages"][-1]["content"]
    with pytest.raises(IncompleteOutputException):
        create(response_model=Amount, messages=[])
    assert len(requests) == 3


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
    events = [SimpleNamespace(type="response.output_item.added", output_index=0, item=call)]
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
@given(value=st.integers(), target=st.booleans(), parallel=st.booleans())
def test_chat_replays_only_declared_calls_and_pairs_every_reply(provider, value, target, parallel):
    """A validation retry must never claim a foreign tool ran."""
    calls = [tool_call("Search", {"cents": value}, "other")]
    if target:
        calls.append(tool_call("Total", {"cents": value}, "requested"))
    raw = chat_completion(content="extract", tool_calls=calls)
    for mode in (Mode.TOOLS, Mode.MD_JSON):
        handler = mode_registry.get_handlers(provider, mode)
        _, kwargs = handler.request_handler(Amount, {"messages": []})
        if parallel and mode == Mode.TOOLS:
            kwargs["tools"].append({"type": "function", "function": {"name": "Alternate"}})
        turns = handler.reask_handler(kwargs, raw, ValueError("invalid amount"))["messages"]
        sent = [call["id"] for turn in turns for call in turn.get("tool_calls", ())]
        results = [turn["tool_call_id"] for turn in turns if turn["role"] == "tool"]
        assert sent == results == (["requested"] if target and mode == Mode.TOOLS else [])
        assert "invalid amount" in turns[-1]["content"]
    assert raw.choices[0].message.tool_calls == calls
