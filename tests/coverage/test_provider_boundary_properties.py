"""Properties of stream boundaries and remote media destinations."""

import asyncio
from collections.abc import Iterable
from ipaddress import IPv6Address
from types import SimpleNamespace
from typing import Any, cast

import pytest
from hypothesis import given, settings, strategies as st
from pydantic import BaseModel, ValidationError

from instructor.batch import BatchProcessor, BatchRequest
from instructor.v2.core.errors import IncompleteOutputException
from instructor.v2.core.remote import RemoteFetchError, _validate_public_url
from instructor.v2.dsl.iterable import _ToolCallStart
from instructor.v2.providers.anthropic.handlers import AnthropicJSONHandler
from instructor.v2.providers.mistral.handlers import MistralJSONSchemaHandler
from instructor.v2.providers.openai.handlers import OpenAIToolsHandler
from instructor.v2.providers.xai.handlers import XAIJSONSchemaHandler
from tests.coverage._streams import async_items, collect_chunks


@given(st.lists(st.tuples(st.integers(0, 4), st.text(max_size=16)), max_size=20), st.booleans())
def test_calls_flush_in_index_order_before_truncation(fragments: list[tuple[int, str]], single: bool) -> None:
    """ec68a915. Interleaved calls must retain both boundaries and fragment order."""
    chunks = []
    for index, text in fragments:
        call = SimpleNamespace(index=index, function=SimpleNamespace(arguments=text))
        choice = SimpleNamespace(delta=SimpleNamespace(tool_calls=[call]))
        chunks.append(SimpleNamespace(choices=[choice]))
    chunks.append(SimpleNamespace(choices=[SimpleNamespace(finish_reason="length")]))
    expected = []
    for index in range(1 if single else 5):
        group = [text for i, text in fragments if i == index]
        expected.extend((text, index > 0 and n == 0) for n, text in enumerate(group))

    handler = OpenAIToolsHandler()
    sync_result = []
    with pytest.raises(IncompleteOutputException):
        for part in handler.extract_streaming_json(chunks, single_model=single, require_complete=True):
            sync_result.append((part, isinstance(part, _ToolCallStart)))

    async def check_async() -> None:
        async_result = []
        with pytest.raises(IncompleteOutputException):
            async for part in handler.extract_streaming_json_async(
                async_items(chunks), single_model=single, require_complete=True
            ):
                async_result.append((part, isinstance(part, _ToolCallStart)))
        assert async_result == expected

    assert sync_result == expected
    asyncio.run(check_async())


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
def test_async_iterable_keeps_explicit_token_budget(budget: int) -> None:
    from instructor import AsyncInstructor

    async def echo(**request: Any) -> Any:
        assert request["stream"] is True
        return async_items([request["token_budget"]])

    async def run() -> None:
        client = AsyncInstructor(client=None, create=echo, token_budget=budget + 1)
        stream = await client.create(response_model=cast(Any, Iterable[int]), messages=[], token_budget=budget)
        assert [item async for item in stream] == [budget]

    asyncio.run(run())


@given(
    st.lists(
        st.sampled_from(["enum", "format", "anyOf", "minLength", "properties", "items"]),
        min_size=1,
        max_size=6,
        unique=True,
    )
)
def test_google_schema_keeps_literal_property_names(names: list[str]) -> None:
    pytest.importorskip("google.genai")
    from instructor.v2.providers.gemini.utils import map_to_genai_schema

    record = {
        "type": "object",
        "properties": {name: {"type": "string", "enum": ["yes", "no"]} for name in names},
        "required": names,
    }
    schema = map_to_genai_schema({"type": "array", "items": record})
    assert schema.items is not None and schema.items.properties is not None
    assert list(schema.items.properties) == schema.items.required == names
    assert all(prop.format == "enum" for prop in schema.items.properties.values())


@given(st.lists(st.integers(-1000, 1000), min_size=1, max_size=10))
def test_parallel_batches_are_atomic_and_replies_match_every_id(values: list[int]):
    """#2485, c16d622e, fcaf722a, 02f4b0bb. Reask atomically and replay valid SDK blocks."""

    from instructor.v2.core.mode import Mode
    from instructor.v2.dsl.parallel import ParallelModel
    from instructor.v2.providers.anthropic.handlers import AnthropicToolsHandler
    from instructor.v2.providers.mistral.handlers import MistralToolsHandler
    from tests.coverage._anthropic import message, tool
    from tests.coverage._openai import chat_completion, tool_call

    class Count(BaseModel):
        value: int

    model = ParallelModel(Iterable[Count])
    assert ParallelModel(model) is model
    records = [{"value": n} for n in values] + [{}]
    ids = [f"call_{n}" for n in range(len(records))]
    chat = chat_completion(tool_calls=[tool_call("Count", data, ref) for ref, data in zip(ids, records, strict=True)])
    with pytest.raises(ValidationError) as failure:
        model.from_response(chat, Mode.PARALLEL_TOOLS)

    original = {"messages": [{"role": "user", "content": "Count"}]}
    for handler in (OpenAIToolsHandler(), MistralToolsHandler()):
        updated = handler.handle_reask(original, chat, failure.value)
        assert [msg["tool_call_id"] for msg in updated["messages"][2:]] == ids

    calls = [tool("Count", data, ref) for ref, data in zip(ids, records, strict=True)]
    # Bedrock sends an explicit null caller, which Anthropic rejects on replay (#2277).
    calls[-1] = calls[-1].model_copy(update={"caller": None})
    claude = message(*calls, stop_reason="tool_use")
    updated = AnthropicToolsHandler().handle_reask(original, claude, failure.value)
    assert [msg["tool_use_id"] for msg in updated["messages"][-1]["content"]] == ids
    for block in updated["messages"][-2]["content"]:
        assert "caller" not in block and None not in block.values()
    assert original == {"messages": [{"role": "user", "content": "Count"}]}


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

    calls = []

    class Row(BaseModel):
        label: str

        @classmethod
        def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
            calls.append(cls)
            return super().model_json_schema(*args, **kwargs)

    turns = [[{"role": "system", "content": text}] if text is not None else [] for text in prompts]
    output = BatchProcessor("anthropic/local", Row).create_batch_from_messages(turns)
    assert isinstance(output, io.BytesIO)
    assert len(calls) == (1 if prompts else 0)
    expected = [
        BatchRequest(
            custom_id=f"request-{i}", model="local", messages=messages, response_model=Row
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

    parts = [types.Part.from_text(text=text)] if text else []
    content = types.Content(role="model", parts=parts)
    response = types.GenerateContentResponse(candidates=[types.Candidate(content=content)] if text else [])
    turns = list(history)
    reask = reask_genai_tools if tools else reask_genai_structured_outputs
    reply = reask({"contents": turns}, response, ValueError("Fix this"))["contents"]
    assert reply[:-1] == history + ([content] if text else [])
    assert turns == history and "Fix this" in reply[-1].parts[0].text
    if text:
        assert reply[-2] is content


@settings(max_examples=35)
@given(st.lists(st.integers(0, 99), max_size=15), st.booleans())
async def test_google_streams_skip_empty_events_and_signal_limits(values, asynchronous):
    """a8fc1988, 61718fb6, 41f050c7. Trailing metadata cannot erase truncation."""
    from instructor.v2.providers.genai.handlers import GenAIStructuredOutputsHandler

    empty = SimpleNamespace(candidates=[])
    limit = SimpleNamespace(candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")])
    chunks = [empty]
    expected = list(map(str, values))
    for text in expected:
        content = SimpleNamespace(parts=[SimpleNamespace(text=text)])
        chunks.extend([SimpleNamespace(text=text, candidates=[SimpleNamespace(content=content)]), empty])

    handler = GenAIStructuredOutputsHandler()
    assert await collect_chunks(handler, chunks, asynchronous) == expected
    with pytest.raises(IncompleteOutputException) as exc:
        await collect_chunks(handler, [*chunks, limit, empty], asynchronous, require_complete=True)
    assert exc.value.last_completion is limit


@pytest.mark.parametrize(
    "kind, strict", [(AnthropicJSONHandler, None), (MistralJSONSchemaHandler, True), (XAIJSONSchemaHandler, False)]
)
def test_extension_receives_provider_extractor_and_explicit_validation_options(kind, strict):
    text = '{"answer": 2.5}'
    if kind is MistralJSONSchemaHandler:
        from tests.coverage._mistral import event

        chunk = event(content=text)
    elif kind is AnthropicJSONHandler:
        chunk = SimpleNamespace(delta=SimpleNamespace(text=text))
    else:
        chunk = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])
    events = [chunk]
    context = None if strict is None else {"request_id": "custom"}

    class Extension(BaseModel):
        answer: float

        @classmethod
        def from_streaming_response(cls, response, stream_extractor, **options):
            assert response is events
            assert options == ({} if context is None else {"context": context, "strict": strict})
            yield cls.model_validate_json("".join(stream_extractor(response)), **options)
            yield cls(answer=3.0)

    result = kind()._parse_streaming_response(Extension, events, context, strict)
    assert result == [Extension(answer=2.5), Extension(answer=3.0)]
