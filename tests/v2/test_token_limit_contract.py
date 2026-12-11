"""Real provider events must flush complete items before reporting truncation."""

from datetime import date
from functools import partial

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel

from instructor import Mode, Partial, Provider
from instructor.v2.core.errors import IncompleteOutputException
from instructor.v2.core.registry import mode_registry
from instructor.v2.dsl.iterable import IterableModel
from tests.coverage._openai import chat_chunk, response_deltas
from tests.coverage._streams import async_items, collect_items


class Item(BaseModel):
    name: str


class Items(BaseModel):
    tasks: list[Item]


PREFIX = '{"tasks": [{"name": "Ada"}'


def chat(mode, limit):
    delta = {"content": PREFIX}
    if mode is Mode.TOOLS:
        call = {"name": "Item", "arguments": PREFIX}
        delta = {"tool_calls": [{"index": 0, "id": "c0", "type": "function", "function": call}]}
    return [chat_chunk(delta), chat_chunk({}, finish_reason="length" if limit else "stop")]


def responses(_mode, limit):
    from openai.types.responses import Response, ResponseCompletedEvent, ResponseIncompleteEvent
    from openai.types.responses.response import IncompleteDetails

    if limit:
        details = IncompleteDetails(reason="max_output_tokens")
        response = Response.model_construct(status="incomplete", incomplete_details=details)
        end = ResponseIncompleteEvent(type="response.incomplete", sequence_number=2, response=response)
    else:
        response = Response.model_construct(status="completed")
        end = ResponseCompletedEvent(type="response.completed", sequence_number=2, response=response)
    return [*response_deltas("fc-0", PREFIX), end]


def anthropic(_mode, limit):
    from anthropic.types import RawContentBlockDeltaEvent, RawMessageDeltaEvent

    delta = {"type": "input_json_delta", "partial_json": PREFIX}
    stop = {"stop_reason": "max_tokens" if limit else "end_turn", "stop_sequence": None}
    return [
        RawContentBlockDeltaEvent.model_validate({"type": "content_block_delta", "index": 0, "delta": delta}),
        RawMessageDeltaEvent.model_validate({"type": "message_delta", "delta": stop, "usage": {"output_tokens": 1}}),
    ]


def genai(mode, limit, *, empty=False, two=False):
    types = pytest.importorskip("google.genai.types")

    def event(parts, finish=None):
        content = None if parts is None else types.Content(role="model", parts=parts)
        return types.GenerateContentResponse(candidates=[types.Candidate(content=content, finish_reason=finish)])

    # A thought may precede or follow a function in the same event, or split text events.
    thought = types.Part(thought=True, text='checking {"name": "x"}')
    noise = [event(None), event([]), event([thought])]
    if mode is Mode.TOOLS:
        names = ["Ada", "Bob"] if two else ["Ada"]
        call = types.FunctionCall(name="IterableItem", args={"tasks": [{"name": n} for n in names]})
        parts = [thought, types.Part(function_call=call)]
        body = [*noise, event(parts if empty else parts[::-1])]
    else:
        suffix = ', {"name":"Bob"}]}' if two else (", " if limit else "]}")
        body = [event([types.Part(text=PREFIX)]), *noise, event([types.Part(text=suffix)])]
    return [*body, event(None if empty else [], "MAX_TOKENS" if limit else "STOP")]


@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.JSON])
async def test_genai_skips_thoughts_without_losing_items(mode, asynchronous):
    events = genai(mode, False, two=True)
    items = stream(Provider.GENAI, mode, IterableModel(Item), events, asynchronous)
    assert await collect_items(items, asynchronous) == [Item(name="Ada"), Item(name="Bob")]


def cohere(_mode, limit):
    sdk = pytest.importorskip("cohere")
    delta = {"message": {"content": {"text": PREFIX}}}
    return [
        sdk.ContentDeltaStreamedChatResponseV2(type="content-delta", index=0, delta=delta),
        sdk.MessageEndStreamedChatResponseV2(
            type="message-end", delta={"finish_reason": "MAX_TOKENS" if limit else "COMPLETE"}
        ),
    ]


def mistral(mode, limit):
    from tests.coverage._mistral import event, tool_call

    # A Mistral tool delta carries the entire argument object.
    first = event(tool_calls=[tool_call("Item", PREFIX + "]}", "t")]) if mode is Mode.TOOLS else event(content=PREFIX)
    return [first, event(finish_reason="length" if limit else "stop")]


def xai(mode, limit):
    chat = pytest.importorskip("xai_sdk.chat")
    finish = "REASON_MAX_LEN" if limit else "REASON_STOP"
    call = dict(id="c", function=dict(name="Item", arguments=PREFIX))
    if mode is Mode.TOOLS:
        native = chat.chat_pb2.GetChatCompletionResponse(choices=[{"message": {"tool_calls": [call]}}])
        final = chat.chat_pb2.GetChatCompletionResponse(choices=[{"finish_reason": finish}])
        return [(chat.Response(reply, 0), None) for reply in (native, final)]
    return [
        chat.chat_pb2.GetChatCompletionChunk(choices=[event])
        for event in ({"delta": {"content": PREFIX}}, {"finish_reason": finish})
    ]


stream_cases = pytest.mark.parametrize(
    ("provider", "mode", "build"),
    [
        (Provider.OPENAI, Mode.TOOLS, chat),
        (Provider.OPENAI, Mode.JSON, chat),
        (Provider.OPENAI, Mode.RESPONSES_TOOLS, responses),
        (Provider.ANTHROPIC, Mode.TOOLS, anthropic),
        (Provider.GENAI, Mode.TOOLS, genai),
        (Provider.GENAI, Mode.JSON, genai),
        (Provider.GENAI, Mode.TOOLS, partial(genai, empty=True)),
        (Provider.GENAI, Mode.JSON, partial(genai, empty=True)),
        (Provider.COHERE, Mode.TOOLS, cohere),
        (Provider.XAI, Mode.TOOLS, xai),
        (Provider.XAI, Mode.JSON_SCHEMA, xai),
        (Provider.MISTRAL, Mode.TOOLS, mistral),
        (Provider.MISTRAL, Mode.JSON_SCHEMA, mistral),
    ],
)


def stream(provider, mode, model, chunks, asynchronous):
    parser = mode_registry.get_handlers(provider, mode).response_parser
    events = async_items(chunks) if asynchronous else iter(chunks)
    return parser(events, model, stream=True, is_async=asynchronous)


@stream_cases
@pytest.mark.parametrize("limit", [False, True])
async def test_iterable_yields_then_reports_stop(provider, mode, build, asynchronous, limit):
    chunks = build(mode, limit)
    items = stream(provider, mode, IterableModel(Item), chunks, asynchronous)
    first = await anext(items) if asynchronous else next(items)
    assert first == Item(name="Ada")
    if not limit:
        assert await collect_items(items, asynchronous) == []
        return
    with pytest.raises(IncompleteOutputException) as exc:
        await anext(items) if asynchronous else next(items)
    if mode is Mode.RESPONSES_TOOLS:
        assert exc.value.last_completion is chunks[-1].response
        assert "max_output_tokens" in str(exc.value)
    else:
        assert exc.value.last_completion is chunks[-1]


@stream_cases
async def test_truncated_partial_preserves_latest_snapshot(provider, mode, build, asynchronous):
    items = stream(provider, mode, Partial[Items], build(mode, True), asynchronous)
    snapshots = await collect_items(items, asynchronous)
    assert snapshots[-1].tasks[0].name == "Ada"


class Dated(BaseModel):
    day: date


@given(st.dates(), st.booleans())
def test_valid_json_dates_cannot_hide_claude_token_limits(day: date, beta: bool):
    """ba667844, 4860ca8d, 8c3d49a9. A valid answer still needs a normal finish."""
    from anthropic.types.beta import BetaMessage

    from tests.coverage._anthropic import message, tool

    reply = message(tool("Dated", {"day": day.isoformat()}), stop_reason="tool_use")
    response = BetaMessage.model_validate(reply.model_dump()) if beta else reply
    parse = mode_registry.get_handlers(Provider.ANTHROPIC, Mode.TOOLS).response_parser
    assert parse(response, Dated, strict=True).day == day
    response.stop_reason = "max_tokens"
    with pytest.raises(IncompleteOutputException) as error:
        parse(response, Dated, strict=True)
    assert error.value.last_completion is response
