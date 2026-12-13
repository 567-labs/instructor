"""Properties of stream boundaries and remote media destinations."""

from collections.abc import Iterable
from ipaddress import IPv6Address
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
from hypothesis import given, settings, strategies as st

from instructor import Mode, Provider
from instructor.batch import BatchProcessor, BatchRequest
from instructor.v2.core.errors import IncompleteOutputException
from instructor.v2.core.registry import mode_registry
from instructor.v2.core.remote import RemoteFetchError, _validate_public_url
from instructor.v2.dsl.iterable import _ToolCallStart
from instructor.v2.providers.openai.handlers import OpenAIToolsHandler
from tests.coverage._openai import chat_chunk
from tests.coverage._streams import async_items, chat_events, collect_chunks
from tests.v2._answers import Value, sdk_response


@pytest.mark.parametrize("single,count", [(True, 1), (False, 5)])
@given(fragments=st.lists(st.tuples(st.integers(0, 4), st.text(max_size=16)), max_size=20))
async def test_calls_flush_in_index_order_before_truncation(fragments: list[tuple[int, str]], single: bool, count: int):
    """ec68a915. Interleaved calls must retain both boundaries and fragment order."""
    chunks = [chat_chunk({"tool_calls": [{"index": i, "function": {"arguments": text}}]}) for i, text in fragments]
    chunks.append(chat_chunk({}, finish_reason="length"))
    expected = []
    for index in range(count):
        group = [text for i, text in fragments if i == index]
        expected.extend((text, index > 0 and n == 0) for n, text in enumerate(group))

    handler = OpenAIToolsHandler()
    for stream in (
        async_items(handler.extract_streaming_json(chunks, single_model=single, require_complete=True)),
        handler.extract_streaming_json_async(async_items(chunks), single_model=single, require_complete=True),
    ):
        observed = []
        with pytest.raises(IncompleteOutputException):
            async for part in stream:
                observed.append((part, isinstance(part, _ToolCallStart)))
        assert observed == expected


@given(st.integers(0, 2**24 - 1))
def test_ipv6_wrappers_cannot_hide_private_media_destinations(suffix: int) -> None:
    """01469b69. The destination remains private across IPv6 transition formats."""
    private = (10 << 24) | suffix
    for prefix, bits in (
        ("::", private),
        ("::ffff:0:0", private),
        ("64:ff9b::", private),
        ("64:ff9b:1::", private),
        ("2002::", private << 80),
        ("2001:0:808:808::", private ^ 0xFFFFFFFF),
    ):
        host = IPv6Address(int(IPv6Address(prefix)) | bits)
        with pytest.raises(RemoteFetchError, match="non-public"):
            _validate_public_url(f"https://[{host}]/image")


@given(st.integers(1, 1000))
async def test_async_iterable_keeps_explicit_token_budget(budget: int) -> None:
    from instructor import AsyncInstructor

    async def echo(**request: Any) -> Any:
        assert request["stream"] is True
        return async_items([request["token_budget"]])

    client = AsyncInstructor(client=None, create=echo, token_budget=budget + 1)
    stream = await client.create(response_model=cast(Any, Iterable[int]), messages=[], token_budget=budget)
    assert [item async for item in stream] == [budget]


schema_keywords = ("enum", "format", "anyOf", "minLength", "properties", "items")


@given(st.lists(st.sampled_from(schema_keywords), min_size=1, unique=True))
def test_google_schema_keeps_literal_property_names(names: list[str]) -> None:
    pytest.importorskip("google.genai")
    from instructor.v2.providers.gemini.utils import map_to_genai_schema

    record = {
        "type": "object",
        "properties": {name: {"type": "string", "enum": ["yes", "no"]} for name in names},
        "required": names,
    }
    schema = map_to_genai_schema({"type": "array", "items": record})
    assert schema.items is not None
    assert schema.items.properties is not None
    assert list(schema.items.properties) == schema.items.required == names
    assert all(prop.format == "enum" for prop in schema.items.properties.values())


@given(st.lists(st.text(max_size=32), max_size=8))
def test_cohere_native_history_survives_request_and_retry(turns: list[str]) -> None:
    from instructor.v2.providers.cohere.handlers import CohereToolsHandler

    handler = CohereToolsHandler()
    history = [{"role": "user", "message": turn} for turn in turns]
    _, request = handler.prepare_request(None, {"message": "next", "chat_history": history})
    retry = handler.handle_reask(request, SimpleNamespace(text="invalid"), ValueError("wrong"))
    assert request["chat_history"] == history
    assert [item["message"] for item in retry["chat_history"]] == [*turns, "next"]


@given(st.lists(st.one_of(st.none(), st.text(max_size=32)), max_size=10))
def test_batch_template_is_local_and_never_shares_system_turns(prompts: list[str | None]) -> None:
    """e3b69348. System turns belong only to their own batch request."""
    import io
    import json
    from unittest.mock import patch

    turns = [[{"role": "system", "content": text}] if text is not None else [] for text in prompts]
    with patch.object(Value, "model_json_schema", wraps=Value.model_json_schema) as render:
        output = BatchProcessor("anthropic/local", Value).create_batch_from_messages(turns)
    assert isinstance(output, io.BytesIO)
    assert render.call_count == int(bool(prompts))
    expected = [
        BatchRequest(
            custom_id=f"request-{i}", model="local", messages=messages, response_model=Value
        ).to_anthropic_format()
        for i, messages in enumerate(turns)
    ]
    assert [json.loads(line) for line in output] == expected


@given(st.sampled_from(["https://example.invalid/", "file:///"]), st.uuids())
def test_google_schemas_only_resolve_local_references(prefix, name):
    from instructor.v2.core.errors import ConfigurationError
    from instructor.v2.providers.gemini.utils import map_to_gemini_function_schema

    remote = {"$ref": f"{prefix}{name}"}
    with pytest.raises(ConfigurationError, match="Only local"):
        map_to_gemini_function_schema({"type": "array", "items": remote})
    local = {"$defs": {str(name): {"type": "integer"}}, "items": {"$ref": f"#/$defs/{name}"}}
    assert map_to_gemini_function_schema(local)["items"] == {"type": "integer"}


@given(st.lists(st.text(max_size=24), max_size=8), st.text(max_size=20), st.booleans())
def test_google_retry_keeps_prose_and_history(history, text, tools):
    """deec62fb, b74babd9. Even blocked replies leave correction feedback."""
    from google.genai import types

    from instructor.v2.providers.genai.handlers import reask_genai_structured_outputs, reask_genai_tools

    content = types.Content(role="model", parts=[types.Part.from_text(text=text)])
    candidates = [types.Candidate(content=content)] if text else []
    response = types.GenerateContentResponse(candidates=candidates)
    turns = list(history)
    reask = reask_genai_tools if tools else reask_genai_structured_outputs
    reply = reask({"contents": turns}, response, ValueError("Fix this"))["contents"]
    assert turns == history
    assert "Fix this" in reply.pop().parts[0].text
    if text:
        assert reply.pop() is content
    assert reply == history


@pytest.mark.parametrize(
    "provider,mode",
    [(Provider.GENAI, Mode.JSON)]
    + [(Provider.ANTHROPIC, mode) for mode in (Mode.JSON, Mode.JSON_SCHEMA, Mode.TOOLS, Mode.PARALLEL_TOOLS)],
    ids=lambda p: p.value,
)
@settings(max_examples=35)
@given(parts=st.lists(st.text(min_size=1, max_size=12) | st.integers(0, 99).map(str), max_size=15))
async def test_streams_skip_empty_events_and_signal_limits(provider, mode, parts, asynchronous):
    """faa7fbb1, 2a04f1b6, a8fc1988, 61718fb6, 41f050c7. Trailing metadata cannot erase truncation."""
    factory = mode_registry.get_handler_class(provider, mode)
    assert factory
    handler = factory()
    if provider is Provider.GENAI:
        empty = SimpleNamespace(candidates=[])
        limit = SimpleNamespace(candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")])
        events = [sdk_response(provider, [], text=part) for part in parts]
    else:
        empty = SimpleNamespace(delta=SimpleNamespace(text=""))
        limit = SimpleNamespace(delta=SimpleNamespace(stop_reason="max_tokens"))
        events = [SimpleNamespace(delta=SimpleNamespace(text=p, partial_json=p)) for p in parts]
    chunks = [object(), empty, *(item for event in events for item in (event, empty))]
    assert await collect_chunks(handler, chunks, asynchronous) == parts
    with pytest.raises(IncompleteOutputException) as exc:
        await collect_chunks(handler, [*chunks, limit, empty], asynchronous, require_complete=True)
    assert exc.value.last_completion is limit
    if provider is Provider.ANTHROPIC:
        handler.mode = Mode.MD_JSON
        assert not await collect_chunks(handler, [SimpleNamespace(delta=SimpleNamespace(text="ignore"))], asynchronous)


@pytest.mark.parametrize(
    "provider,mode,strict",
    [
        (Provider.ANTHROPIC, Mode.JSON, None),
        (Provider.MISTRAL, Mode.JSON_SCHEMA, True),
        (Provider.XAI, Mode.JSON_SCHEMA, False),
        (Provider.OPENAI, Mode.JSON, True),
    ],
)
@pytest.mark.parametrize("signature", ["explicit", "absent", "opaque"])
def test_extension_receives_provider_extractor_and_explicit_validation_options(
    provider, mode, strict, signature, monkeypatch
):
    kind = mode_registry.get_handler_class(provider, mode)
    assert kind
    events = chat_events(provider, mode, "Value", ['{"value": 2}'])
    expected = {} if strict is None else {"context": {"request_id": "custom"}, "strict": strict}

    class Extension(Value):
        @classmethod
        def from_streaming_response(cls, response, *, stream_extractor, **options):
            assert response is events
            assert options == expected
            yield cls.model_validate_json("".join(stream_extractor(response)), **options)
            yield cls(value=3)

    expected_mode = mode if signature == "explicit" and provider is not Provider.ANTHROPIC else None

    class WithMode(Extension):
        @classmethod
        def from_streaming_response(cls, response, *, stream_extractor, mode=None, **options):
            assert mode is expected_mode
            return super().from_streaming_response(response, stream_extractor=stream_extractor, **options)

    model = Extension if signature == "absent" else WithMode
    if signature == "opaque":
        monkeypatch.setattr("inspect.signature", Mock(side_effect=ValueError))
    assert kind()._parse_streaming_response(model, events, expected.get("context"), strict) == [
        model(value=2),
        model(value=3),
    ]
