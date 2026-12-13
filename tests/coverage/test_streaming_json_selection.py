from __future__ import annotations

from collections.abc import AsyncGenerator, Generator, Iterable
from types import SimpleNamespace

import pytest
from hypothesis import example, given, strategies as st
from pydantic import ValidationError

from instructor import Mode, Provider
from instructor.v2.core.json import MAX_JSON_EXTRACTION_CHARS, extract_json_from_codeblock
from instructor.v2.core.registry import mode_registry
from instructor.v2.dsl.iterable import IterableBase, IterableModel
from instructor.v2.dsl.partial import Partial
from instructor.v2.providers.openai.handlers import OpenAIMDJSONHandler
from tests._models import Answer, User
from tests.coverage import _streams as streams
from tests.coverage._openai import chat_chunk
from tests.v2._answers import Answer as NumericAnswer


def event(content):
    return chat_chunk({"content": content})


@pytest.mark.parametrize("fenced", [False, True])
async def test_md_json_grouping_preserves_public_chunks_and_final_selection(fenced, asynchronous):
    handler = OpenAIMDJSONHandler()
    candidates = ['{"value":1}', '{"tasks":[{"value":2}]}']
    payload = "".join(candidates)
    text = f'{{"ignore":1}} ```json\n{payload}\n```' if fenced else payload
    events = [event(char) for char in text]

    for group, single, expected in [
        (False, False, list(payload)),
        (True, False, candidates),
        (True, True, [candidates[-1]]),
    ]:
        assert (
            await streams.collect_chunks(handler, events, asynchronous, single_model=single, _group_candidates=group)
            == expected
        )


@pytest.mark.parametrize("provider", [Provider.OPENAI, Provider.MISTRAL, Provider.XAI, Provider.ANTHROPIC])
async def test_single_model_waits_for_the_last_valid_object(provider, asynchronous):
    mode = Mode.JSON if provider is Provider.ANTHROPIC else Mode.MD_JSON
    handler_type = mode_registry.get_handler_class(provider, mode)
    assert handler_type
    chunks = ['example {"wrong":true}\n```json\n{"value":1}\n```\n', 'final {"value":', '2} {"unfinished":']
    assert extract_json_from_codeblock("".join(chunks)) == '{"value":2}'
    events = streams.chat_events(provider, mode, "Answer", chunks)
    result = await streams.parse_stream(handler_type(), Partial[Answer], iter(events), asynchronous, stream=True)
    assert [item.value for item in result] == [2]


async def test_invalid_final_answer_triggers_validation_and_iterables_keep_all_items(asynchronous):
    handler = OpenAIMDJSONHandler()
    with pytest.raises(ValidationError):
        await streams.parse_stream(
            handler, Partial[Answer], [event('{"value":1}{"wrong":true}')], asynchronous, stream=True
        )
    events = [event('[{"value":1}]'), event('[{"value":2}]'), event("{invalid}")]
    items = await streams.parse_stream(handler, IterableModel(Answer), events, asynchronous, stream=True)
    assert items == [Answer(value=1), Answer(value=2)]


async def test_single_model_size_limit_and_incomplete_fallback(asynchronous):
    chunks = ["example ```json\n", '{"value":12']

    assert await streams.extract_json(chunks, asynchronous, single_model=True) == '{"value":12'
    assert await streams.extract_json([*chunks, "```"], asynchronous) == '{"value":12'
    with pytest.raises(ValueError, match="1 MiB"):
        await streams.extract_json([" " * MAX_JSON_EXTRACTION_CHARS, "x"], asynchronous, single_model=True)


@pytest.mark.parametrize("prefix", ['user said {"value":99}', '{"value":99} before the answer'])
async def test_iterable_prefers_fenced_items_over_prose(prefix, asynchronous):
    fence = "```"
    text = prefix + "\n" + fence + 'json\n[{"value":1},{"value":2}]\n' + fence + ' after {"value":88}'
    assert await streams.extract_json(text, asynchronous) == '[{"value":1},{"value":2}]'
    result = await streams.parse_stream(
        OpenAIMDJSONHandler(), IterableModel(Answer), map(event, text), asynchronous, stream=True
    )
    assert result == [Answer(value=1), Answer(value=2)]


CHAT = [Provider.OPENAI, Provider.MISTRAL, Provider.WRITER, Provider.XAI]
STREAMS = [(p, m) for p in CHAT for m in (Mode.TOOLS, Mode.MD_JSON, Mode.JSON_SCHEMA)]
STREAMS += [(Provider.OPENAI, Mode.JSON), (Provider.OPENAI, Mode.RESPONSES_TOOLS)]
STREAMS += [(Provider.ANTHROPIC, mode) for mode in (Mode.TOOLS, Mode.JSON)]
ADA = User(name="Ada", age=36)
NUMBER = NumericAnswer(answer=12)


def check_stream_request(provider, mode, request, name):
    assert request["stream"] is True
    if mode is Mode.MD_JSON:
        assert [row["role"] for row in request["messages"]] == ["system", "user"]
        assert "json_schema" in request["messages"][0]["content"]
    elif provider is Provider.XAI and mode is Mode.JSON_SCHEMA:
        assert request["_xai_json_schema"]["name"] == name
    elif mode is Mode.TOOLS and provider is not Provider.XAI:
        (tool,) = request["tools"]
        assert (tool if provider is Provider.ANTHROPIC else tool["function"])["name"] == name
        if provider is Provider.OPENAI:
            assert request["tool_choice"] != "auto"


@pytest.mark.parametrize("provider,mode", STREAMS, ids=lambda p: p.value)
@given(
    reply=st.sampled_from([ADA, NUMBER, [ADA], [ADA, User(name="Lin", age=29)]]) | st.lists(st.integers(), max_size=8),
    cuts=st.lists(st.integers(0, 1000), max_size=32),
)
@example(reply=ADA, cuts=[11])
@example(reply=[ADA], cuts=[15])
@example(reply=NUMBER, cuts=[11, 19])
@example(reply=[1, 23], cuts=[11, 13])
async def test_stream_parser_consumes_request_marker(provider, mode, asynchronous, reply, cuts):
    """aa0db2ae, d6561c7a. The prepared schema owns the legacy stream marker for any split."""
    handler_type = mode_registry.get_handler_class(provider, mode)
    assert handler_type
    handler = handler_type()
    many = isinstance(reply, list)
    if many:
        item = type(reply[0]) if reply else int
        use_hint = mode is Mode.TOOLS and item is User and len(reply) == 1
        schema = Iterable[User] if use_hint else IterableModel(item)
    else:
        schema = streams.partial_api(type(reply))
    model, request = handler.prepare_request(schema, {"stream": True, "messages": []})
    assert model and issubclass(model, IterableBase) == many
    check_stream_request(provider, mode, request, model.__name__)
    text = (model(tasks=reply) if many else reply).model_dump_json()
    parts = streams.partition(f"```json\n{text}\n```" if mode is Mode.MD_JSON else text, cuts)
    events = streams.chat_events(provider, mode, model.__name__, parts)
    source = streams.async_items(events) if asynchronous else iter(events)
    records = handler.parse_response(source, model, validation_context={"id": "stream"}, strict=True)
    if asynchronous:
        assert isinstance(records, AsyncGenerator)
    elif many:
        assert isinstance(records, Generator)
    items = await streams.collect_items(records, asynchronous)
    if parts[0] == '{"name":"Ad':
        assert items[0].name == "Ad"
    assert (items if many else items[-1]) == reply
    assert not handler._consume_streaming_flag(model)


@pytest.mark.parametrize("provider,mode", STREAMS, ids=lambda p: p.value)
async def test_stream_extractors_ignore_empty_events(provider, mode, asynchronous):
    kind = mode_registry.get_handler_class(provider, mode)
    assert kind
    document = '{"name":"Ada"}'
    parts = ["Result:\n```json\n", document, "\n```"] if mode is Mode.MD_JSON else [document]
    noise = [SimpleNamespace(choices=[]), chat_chunk({})]
    if provider is Provider.MISTRAL:
        from tests.coverage._mistral import event

        noise = [object(), event(), event(tool_calls=[])]
    elif mode is Mode.RESPONSES_TOOLS:
        noise = [SimpleNamespace(type="response.output_text.delta")]
    events = streams.chat_events(provider, mode, "User", parts)
    result = await streams.collect_chunks(kind(), [*noise, *events, *noise], asynchronous)
    assert "".join(result) == document
    if mode is not Mode.MD_JSON:
        assert result == [document]


@pytest.mark.parametrize("provider", CHAT)
async def test_iterable_stream_yields_before_reading_ahead_and_closes_its_source(provider, asynchronous):
    kind = mode_registry.get_handler_class(provider, Mode.JSON_SCHEMA)
    assert kind
    handler = kind()
    model = IterableModel(User)
    assert not await streams.parse_stream(handler, model, [], asynchronous, stream=True, strict=None)
    parts = ['{"tasks":[' + ADA.model_dump_json() + ",", "{}]}"]
    chunks = iter(streams.chat_events(provider, Mode.JSON_SCHEMA, model.__name__, parts))
    source = streams.async_items(chunks) if asynchronous else (chunk for chunk in chunks)
    items = handler.parse_response(source, model, stream=True)
    assert (await anext(items) if asynchronous else next(items)) == ADA
    assert len(list(chunks)) == 1
    await streams.resolve(items.aclose() if asynchronous else items.close(), asynchronous)
    assert getattr(source, "ag_frame" if asynchronous else "gi_frame") is None
