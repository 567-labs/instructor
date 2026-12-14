"""Real provider events must flush complete items before reporting truncation."""

import json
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
from tests.coverage._streams import chat_events, collect_items, next_item, stream_source
from tests.coverage._xai import xai_event
from tests.v2._answers import User, genai_response


class Items(BaseModel):
    tasks: list[User]


PREFIX = '{"tasks": [{"name": "Ada"}'


def chat(mode, limit, name):
    delta = {"content": PREFIX}
    if mode is Mode.TOOLS:
        call = {"name": name, "arguments": PREFIX}
        delta = {"tool_calls": [{"index": 0, "id": "c0", "type": "function", "function": call}]}
    return [chat_chunk(delta), chat_chunk({}, finish_reason="length" if limit else "stop")]


def responses(_mode, limit, _name):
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


def anthropic(mode, limit, name):
    from anthropic.types import RawMessageDeltaEvent

    stop = {"stop_reason": "max_tokens" if limit else "end_turn", "stop_sequence": None}
    return [
        *chat_events(Provider.ANTHROPIC, mode, name, [PREFIX]),
        RawMessageDeltaEvent.model_validate({"type": "message_delta", "delta": stop, "usage": {"output_tokens": 1}}),
    ]


def genai(mode, limit, name, *, missing=False, names=("Ada",)):
    types = pytest.importorskip("google.genai.types")
    # A thought may precede or follow a function in the same event, or split text events.
    thought = types.Part(thought=True, text='checking {"name": "x"}')
    absent = types.GenerateContentResponse(candidates=[types.Candidate()])
    noise = [absent, genai_response(), genai_response(thought)]
    end = genai_response(finish_reason="MAX_TOKENS" if limit else "STOP")
    if missing:
        end.candidates[0].content = None
    payload = {"tasks": [{"name": n} for n in names]}
    if mode is Mode.TOOLS:
        call = types.Part.from_function_call(name=name, args=payload)
        parts = (thought, call) if missing else (call, thought)
        return [*noise, genai_response(*parts), end]
    suffix = ", " if limit else json.dumps(payload).removeprefix(PREFIX)
    return [genai_response(text=PREFIX), *noise, genai_response(text=suffix), end]


@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.JSON])
async def test_genai_skips_thoughts_without_losing_items(mode, asynchronous):
    model = IterableModel(User)
    events = genai(mode, False, model.__name__, names=("Ada", "Bob"))
    items = stream(Provider.GENAI, mode, model, events, asynchronous)
    assert await collect_items(items, asynchronous) == [User(name="Ada"), User(name="Bob")]


def cohere(_mode, limit, _name):
    sdk = pytest.importorskip("cohere")
    delta = {"message": {"content": {"text": PREFIX}}}
    return [
        sdk.ContentDeltaStreamedChatResponseV2(type="content-delta", index=0, delta=delta),
        sdk.MessageEndStreamedChatResponseV2(
            type="message-end", delta={"finish_reason": "MAX_TOKENS" if limit else "COMPLETE"}
        ),
    ]


def mistral(mode, limit, name):
    from tests.coverage._mistral import event, tool_call

    # A Mistral tool delta carries the entire argument object.
    first = event(tool_calls=[tool_call(name, PREFIX + "]}", "t")]) if mode is Mode.TOOLS else event(content=PREFIX)
    return [first, event(finish_reason="length" if limit else "stop")]


def xai(mode, limit, name):
    finish = "REASON_MAX_LEN" if limit else "REASON_STOP"
    if mode is Mode.TOOLS:
        call = dict(id="c", function=dict(name=name, arguments=PREFIX))
        return [(xai_event(tool_calls=[call]), None), (xai_event(finish=finish), None)]
    return [xai_event(chunk=True, content=PREFIX), xai_event(chunk=True, wire=True, finish=finish)]


stream_cases = pytest.mark.parametrize(
    ("provider", "mode", "build"),
    [
        (Provider.OPENAI, Mode.TOOLS, chat),
        (Provider.OPENAI, Mode.JSON, chat),
        (Provider.OPENAI, Mode.RESPONSES_TOOLS, responses),
        (Provider.ANTHROPIC, Mode.TOOLS, anthropic),
        (Provider.GENAI, Mode.TOOLS, genai),
        (Provider.GENAI, Mode.JSON, genai),
        (Provider.GENAI, Mode.TOOLS, partial(genai, missing=True)),
        (Provider.GENAI, Mode.JSON, partial(genai, missing=True)),
        (Provider.COHERE, Mode.TOOLS, cohere),
        (Provider.XAI, Mode.TOOLS, xai),
        (Provider.XAI, Mode.JSON_SCHEMA, xai),
        (Provider.MISTRAL, Mode.TOOLS, mistral),
        (Provider.MISTRAL, Mode.JSON_SCHEMA, mistral),
    ],
)


def stream(provider, mode, model, chunks, asynchronous):
    parser = mode_registry.get_handlers(provider, mode).response_parser
    return parser(stream_source(chunks, asynchronous), model, stream=True, is_async=asynchronous)


@stream_cases
@pytest.mark.parametrize("limit", [False, True])
async def test_iterable_yields_then_reports_stop(provider, mode, build, asynchronous, limit):
    model = IterableModel(User)
    chunks = build(mode, limit, model.__name__)
    items = stream(provider, mode, model, chunks, asynchronous)
    assert await next_item(items, asynchronous) == User(name="Ada")
    if not limit:
        assert await collect_items(items, asynchronous) == []
        return
    with pytest.raises(IncompleteOutputException) as exc:
        await next_item(items, asynchronous)
    terminal = chunks[-1]
    if mode is Mode.RESPONSES_TOOLS:
        terminal = terminal.response
        assert "max_output_tokens" in str(exc.value)
    assert exc.value.last_completion is terminal


@stream_cases
async def test_truncated_partial_preserves_latest_snapshot(provider, mode, build, asynchronous):
    model = Partial[Items]
    items = stream(provider, mode, model, build(mode, True, model.__name__), asynchronous)
    snapshots = await collect_items(items, asynchronous)
    assert snapshots[-1].tasks[0].name == "Ada"


class Dated(BaseModel):
    day: date


@given(
    st.dates(), st.booleans(), st.sampled_from(["max_tokens", "model_context_window_exceeded", "pause_turn", "refusal"])
)
def test_valid_json_dates_cannot_hide_claude_token_limits(day: date, beta: bool, reason):
    """ba667844, 4860ca8d, 8c3d49a9. A valid answer still needs a normal finish."""
    from anthropic.types.beta import BetaMessage

    from tests.coverage._anthropic import message, tool

    reply = message(tool("Dated", {"day": day.isoformat()}), stop_reason="tool_use")
    response = BetaMessage.model_validate(reply.model_dump()) if beta else reply
    parse = mode_registry.get_handlers(Provider.ANTHROPIC, Mode.TOOLS).response_parser
    assert parse(response, Dated, strict=True).day == day
    response.stop_reason = reason
    with pytest.raises(IncompleteOutputException) as error:
        parse(response, Dated, strict=True)
    assert error.value.last_completion is response


@pytest.mark.parametrize("finish", ["SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "RECITATION", "STOP"])
def test_google_blocks_override_a_valid_payload(finish):
    types = pytest.importorskip("google.genai.types")
    parse = mode_registry.get_handlers(Provider.GENAI, Mode.JSON).response_parser
    event = genai_response(text='{"name":"Ada"}', finish_reason=finish)
    block = "OTHER" if finish == "STOP" else "BLOCKED_REASON_UNSPECIFIED"
    event.prompt_feedback = types.GenerateContentResponsePromptFeedback(block_reason=block)
    with pytest.raises(IncompleteOutputException) as error:
        parse(event, User)
    assert error.value.last_completion is event


@pytest.mark.parametrize("reason", ["ERROR_TOXIC", "TIMEOUT", "ERROR", "USER_CANCEL"])
async def test_cohere_interruptions_remain_terminal_in_partial_streams(reason, asynchronous):
    events = cohere(Mode.TOOLS, False, "")
    events[-1].delta.finish_reason = reason
    with pytest.raises(IncompleteOutputException) as error:
        await collect_items(stream(Provider.COHERE, Mode.TOOLS, Partial[Items], events, asynchronous), asynchronous)
    assert error.value.last_completion is events[-1]


@pytest.mark.parametrize("wire", [False, True])
async def test_xai_time_limit_stops_even_a_partial_stream(wire, asynchronous):
    event = xai_event(chunk=True, wire=wire, finish="REASON_TIME_LIMIT")
    with pytest.raises(IncompleteOutputException, match="REASON_TIME_LIMIT"):
        await collect_items(stream(Provider.XAI, Mode.JSON_SCHEMA, Partial[User], [event], asynchronous), asynchronous)


@given(st.text(), st.sampled_from(["length", "model_length", "error"]))
def test_mistral_stopped_reply_is_rejected_directly_and_in_batches(name, reason):
    from instructor.batch._results import _extract
    from tests.coverage._mistral import response

    raw = response(content=User(name=name).model_dump_json())
    raw.choices[0].finish_reason = reason
    with pytest.raises(IncompleteOutputException):
        mode_registry.get_handlers(Provider.MISTRAL, Mode.JSON_SCHEMA).response_parser(raw, User)
    with pytest.raises(IncompleteOutputException):
        _extract({"response": {"body": raw.model_dump()}}, "mistral")
