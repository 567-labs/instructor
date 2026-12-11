from __future__ import annotations

import importlib
from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

import instructor.v2.providers.mistral.client as mistral_client
from instructor.v2.core.errors import ResponseParsingError
from instructor.v2.core.mode import Mode
from instructor.v2.core.multimodal import PDF
from instructor.v2.core.providers import Provider
from instructor.v2.dsl.iterable import IterableBase, IterableModel
from instructor.v2.dsl.partial import Partial
from instructor.v2.providers.mistral.handlers import MistralJSONSchemaHandler, MistralMDJSONHandler, MistralToolsHandler
from instructor.v2.providers.mistral.multimodal import pdf_to_mistral
from tests._models import User
from tests.coverage._contracts import assert_factory_errors
from tests.coverage._mistral import MODEL, event, response, tool_call
from tests.coverage._streams import async_items, collect_chunks, collect_items, parse_stream, resolve
from tests.v2._answers import Answer
from tests.v2._modes import mode_warning


class FakeMistral:
    def __init__(self) -> None:
        self.chat = MagicMock()
        self.chat.complete_async = AsyncMock()
        self.chat.stream_async = AsyncMock()


def test_runtime_client_class_matches_installed_sdk() -> None:
    assert mistral_client.Mistral is not None
    assert mistral_client.Mistral.__name__ == "Mistral"


@pytest.mark.parametrize("v2", [True, False])
def test_loader_prefers_the_new_client_module(monkeypatch, v2):
    sdk = SimpleNamespace(Mistral=FakeMistral)
    imports = MagicMock(side_effect=[sdk if v2 else SimpleNamespace(), sdk])
    monkeypatch.setattr(importlib, "import_module", imports)
    assert mistral_client._load_mistral_client_type() is FakeMistral
    assert [c.args for c in imports.call_args_list] == (
        [("mistralai.client",)] if v2 else [("mistralai.client",), ("mistralai",)]
    )


def test_mistral_factory_modes(monkeypatch):
    monkeypatch.setattr(mistral_client, "Mistral", FakeMistral)
    sdk = FakeMistral()
    assert_factory_errors(mistral_client.from_mistral, sdk, Provider.MISTRAL, Mode.ANTHROPIC_JSON)
    with mode_warning(Mode.MISTRAL_TOOLS):
        assert mistral_client.from_mistral(sdk, mode=Mode.MISTRAL_TOOLS).mode is Mode.TOOLS


async def test_client_routes_completion_retry_and_stream(monkeypatch, asynchronous):
    monkeypatch.setattr(mistral_client, "Mistral", FakeMistral)
    sdk = FakeMistral()
    complete = sdk.chat.complete_async if asynchronous else sdk.chat.complete
    stream = sdk.chat.stream_async if asynchronous else sdk.chat.stream
    user = {"name": "Ada", "age": 36}
    good = response(tool_calls=[tool_call("User", user, "second")])
    complete.side_effect = [response(tool_calls=[tool_call("User", dict(user, age="bad"), "first")]), good]
    events = [
        event(tool_calls=[]),
        event(tool_calls=[tool_call("PartialUser", '{"name":"Ada"', "part-1")]),
        event(tool_calls=[tool_call("PartialUser", ',"age":36}', "part-2")]),
    ]
    stream.return_value = async_items(events) if asynchronous else events
    client: Any = mistral_client.from_mistral(sdk, use_async=asynchronous, model=MODEL, temperature=0.2)
    options = {"response_model": User, "messages": [{"role": "user", "content": "Extract Ada"}]}
    result = await resolve(client.create(**options, max_retries=2), asynchronous)
    snapshots = await collect_items(client.create_partial(**options), asynchronous)
    assert isinstance(result, User) and vars(result)["_raw_response"] is good
    assert result.model_dump() == snapshots[-1].model_dump() == user
    assert complete.call_count == 2
    retry = complete.call_args.kwargs
    assert (retry["model"], retry["tool_choice"], retry["temperature"]) == (MODEL, "any", 0.2)
    assistant, correction = retry["messages"][-2:]
    assert assistant["role"] == "assistant" and correction["role"] == "tool"
    assert correction["tool_call_id"] == "first" and "Validation Error found" in correction["content"]
    stream.assert_called_once()
    assert "stream" not in stream.call_args.kwargs
    if asynchronous:
        assert complete.await_count == 2
        stream.assert_awaited_once()


async def test_extractors_skip_invalid_and_usage_only_chunks(asynchronous):
    tools = [object(), event(), event(tool_calls=[]), event(tool_calls=[tool_call("Users", '{"tasks":[]}', "chunk")])]
    assert await collect_chunks(MistralToolsHandler(), tools, asynchronous) == ['{"tasks":[]}']
    plain = [object(), event(), event(content='{"answer":2}')]
    assert await collect_chunks(MistralJSONSchemaHandler(), plain, asynchronous) == ['{"answer":2}']
    fenced = [event(content="```json\n"), *plain, event(content="\n```")]
    assert "".join(await collect_chunks(MistralMDJSONHandler(), fenced, asynchronous)) == '{"answer":2}'


def test_parallel_tool_request_and_response_support_multiple_models():
    handler = MistralToolsHandler()
    model = cast(Any, Iterable[User | Answer])
    original = {"messages": [{"role": "user", "content": "Extract all results"}]}
    declared, request = handler.prepare_request(model, original)
    assert declared is model and "tools" not in original
    assert [tool["function"]["name"] for tool in request["tools"]] == ["User", "Answer"]
    assert request["tool_choice"] == "any"

    user = User(name="Ada", age=36)
    calls = [tool_call("User", user.model_dump(), "user"), tool_call("Answer", '{"answer":21}', "answer")]
    parsed = handler.parse_response(response(tool_calls=calls), model, validation_context={"scale": 2}, strict=True)
    assert list(parsed) == [user, Answer(answer=42)]
    with pytest.raises(ResponseParsingError, match="Unknown"):
        handler.parse_response(response(tool_calls=[tool_call("Unknown", {}, "unknown")]), model)


@pytest.mark.parametrize("model", [User, Iterable[User | Answer]])
def test_prose_without_calls_requires_a_correction(model):
    handler = MistralToolsHandler()
    prose = response(content="I cannot call the tool for that.")
    source = {"messages": [{"role": "user", "content": "Extract the user"}]}
    prepared, request = handler.prepare_request(model, source)
    with pytest.raises(ResponseParsingError, match="No tool calls"):
        handler.parse_response(prose, prepared)
    first, assistant, correction = handler.handle_reask(request, prose, ValueError("invalid age"))["messages"]
    assert first == source["messages"][0] and assistant["role"] == "assistant"
    assert correction["role"] == "user" and "invalid age" in correction["content"]
    assert "Recall the function correctly" in correction["content"]


async def test_tool_stream_unwraps_a_task_list(asynchronous):
    handler = MistralToolsHandler()
    model, request = handler.prepare_request(cast(Any, Iterable[User]), {"messages": [], "stream": True})
    assert model is not None and issubclass(model, IterableBase)
    assert request["stream"] is True and len(request["tools"]) == 1
    data = '{"tasks":[{"name":"Ada","age":36},{"name":"Grace","age":40}]}'
    events = [event(tool_calls=[]), event(tool_calls=[tool_call("IterableUser", data, "users")])]
    users = await parse_stream(handler, model, events, asynchronous, validation_context={"id": "stream"}, strict=True)
    assert users == [User(name="Ada", age=36), User(name="Grace", age=40)]


@pytest.mark.parametrize("markdown", [False, True])
async def test_partial_stream_prepares_native_schema_or_markdown(asynchronous, markdown):
    handler = MistralMDJSONHandler() if markdown else MistralJSONSchemaHandler()
    options = {"stream": True, "messages": [] if markdown else [{"role": "user", "content": "Extract Ada"}]}
    assert handler.prepare_request(None, options) == (None, options)
    pieces = ['{"name":"Ada"', ',"age":36}']
    if markdown:
        pieces = ["```json\n", *pieces, "\n```"]
    else:
        options.update(tools=[{"type": "function"}], tool_choice="any")
    model, request = handler.prepare_request(Partial[User], options)
    assert model is not None
    if markdown:
        assert [row["role"] for row in request["messages"]] == ["system", "user"]
        assert "json_schema" in request["messages"][0]["content"]
    else:
        from mistralai.extra import response_format_from_pydantic_model

        assert request["response_format"] == response_format_from_pydantic_model(model)
        assert "tools" not in request and "tool_choice" not in request
    stream = [event(content=part) for part in pieces]
    items = await parse_stream(handler, model, stream, asynchronous, validation_context={"id": "stream"}, strict=True)
    assert items[-1].model_dump() == {"name": "Ada", "age": 36}


def test_mistral_message_conversion_and_pdf_rules():
    url = "https://example.test/report.pdf"
    pdf = PDF(source=url)
    expected = {"type": "document_url", "document_url": url}
    assert pdf_to_mistral(pdf) == expected
    for handler in (MistralToolsHandler(), MistralJSONSchemaHandler()):
        messages = handler.convert_messages([{"role": "user", "content": ["Summarize", pdf]}])
        assert messages[0]["content"][1] == expected
    plain = [{"role": "user", "content": "Summarize the report"}]
    assert MistralMDJSONHandler().convert_messages(plain, autodetect_images=True) == plain
    for source in (url, "/tmp/report.pdf"):
        with pytest.raises(ValueError, match="only supports document URLs"):
            pdf_to_mistral(PDF(source=source, data="cGRm"))


@pytest.mark.parametrize("kind", [MistralJSONSchemaHandler, MistralMDJSONHandler])
async def test_reasoning_is_excluded_from_completions_and_streams(kind, asynchronous):
    sdk = pytest.importorskip("mistralai.client.models")
    thinking = sdk.ThinkChunk(thinking=[sdk.TextChunk(text='draft: {"answer": 1}')])
    handler = kind()
    body = '{"answer": 4}'
    text = body if handler.mode is Mode.JSON_SCHEMA else f"```json\n{body}\n```"
    assert handler.parse_response(response(content=[thinking, sdk.TextChunk(text=text)]), Answer) == Answer(answer=4)
    events = [
        event(content=[thinking]),
        event(content=[sdk.TextChunk(text='{"tasks": [')]),
        event(content=None),
        event(content=body + "]}"),
    ]
    assert await parse_stream(handler, IterableModel(Answer), events, asynchronous, stream=True) == [Answer(answer=4)]
