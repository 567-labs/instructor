from __future__ import annotations

from collections.abc import Iterable
from unittest.mock import create_autospec

import pytest

import instructor.v2.providers.mistral.client as mistral_client
from instructor.v2.core.errors import ResponseParsingError
from instructor.v2.core.mode import Mode
from instructor.v2.core.multimodal import PDF
from instructor.v2.dsl.iterable import IterableModel
from instructor.v2.providers.mistral.handlers import MistralJSONSchemaHandler, MistralMDJSONHandler, MistralToolsHandler
from instructor.v2.providers.mistral.multimodal import pdf_to_mistral
from tests._models import User, turn
from tests.coverage._mistral import MODEL, event, response, tool_call
from tests.coverage._streams import async_items, collect_items, parse_stream, resolve
from tests.v2._answers import Answer


async def test_client_routes_completion_retry_and_stream(asynchronous, own_sdk):
    sdk = await own_sdk(mistral_client.Mistral(api_key="unit", server_url="http://127.0.0.1:9"))
    sdk.chat = create_autospec(sdk.chat, spec_set=True)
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
    client = mistral_client.from_mistral(sdk, use_async=asynchronous, model=MODEL, temperature=0.2)
    messages = turn("Extract Ada")
    result = await resolve(client.create(User, messages, max_retries=2), asynchronous)
    snapshots = await collect_items(client.create_partial(User, messages), asynchronous)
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


def test_partial_stream_uses_the_mistral_format_instead_of_tools():
    from mistralai.extra import response_format_from_pydantic_model

    from instructor import Partial

    handler = MistralJSONSchemaHandler()
    options = dict(stream=True, messages=[dict(role="user", content="extract")])
    assert handler.prepare_request(None, options) == (None, options)
    assert MistralMDJSONHandler().prepare_request(None, options) == (None, options)
    model, request = handler.prepare_request(
        Partial[User], dict(options, tools=[{"type": "function"}], tool_choice="any")
    )
    assert model and request["response_format"] == response_format_from_pydantic_model(model)
    assert "tools" not in request and "tool_choice" not in request
