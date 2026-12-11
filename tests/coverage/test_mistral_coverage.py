from __future__ import annotations

import importlib
from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any, Union, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

import instructor.v2.providers.mistral.client as mistral_client
from instructor.v2.core.errors import ClientError, ModeError, ResponseParsingError
from instructor.v2.core.mode import Mode
from instructor.v2.core.multimodal import PDF
from instructor.v2.core.providers import Provider
from instructor.v2.dsl.iterable import IterableBase, IterableModel
from instructor.v2.dsl.partial import Partial
from instructor.v2.providers.mistral.handlers import MistralJSONSchemaHandler, MistralMDJSONHandler, MistralToolsHandler
from instructor.v2.providers.mistral.multimodal import pdf_to_mistral
from tests._models import User
from tests.coverage._mistral import MODEL, event, response, tool_call
from tests.coverage._streams import async_items, collect_chunks, parse_stream


class Answer(BaseModel):
    answer: float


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


def test_from_mistral_rejects_bad_mode_and_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mistral_client, "Mistral", FakeMistral)

    with pytest.raises(ModeError) as mode_error:
        mistral_client.from_mistral(cast(Any, FakeMistral()), mode=Mode.ANTHROPIC_JSON)
    assert "anthropic_json" in str(mode_error.value)
    assert Provider.MISTRAL.value in str(mode_error.value)

    with pytest.raises(ClientError, match="Got: object"):
        mistral_client.from_mistral(cast(Any, object()), mode=Mode.TOOLS)


def test_from_mistral_warns_for_deprecated_tools_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mistral_client, "Mistral", FakeMistral)

    from instructor.v2.core.mode import reset_deprecated_mode_warnings

    reset_deprecated_mode_warnings()
    with pytest.warns(DeprecationWarning, match="Use Mode.TOOLS instead"):
        client = mistral_client.from_mistral(cast(Any, FakeMistral()), mode=Mode.MISTRAL_TOOLS)

    assert client.mode is Mode.TOOLS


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
    result = client.create(**options, max_retries=2)
    if asynchronous:
        result = await result
    items = client.create_partial(**options)
    snapshots = [item async for item in items] if asynchronous else list(items)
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


def test_only_streamable_models_consume_flags_once():
    tools = MistralToolsHandler()
    users = IterableModel(User)
    for model in (None, User, users):
        tools.mark_streaming_model(model, model is not users)
        assert not tools._consume_streaming_flag(model)
    assert not tools._consume_streaming_flag(cast(Any, object()))
    tools.mark_streaming_model(users, True)
    assert tools._consume_streaming_flag(users)
    assert not tools._consume_streaming_flag(users)


async def test_extractors_skip_invalid_and_usage_only_chunks(asynchronous):
    tools = [object(), event(), event(tool_calls=[]), event(tool_calls=[tool_call("Users", '{"tasks":[]}', "chunk")])]
    assert await collect_chunks(MistralToolsHandler(), tools, asynchronous) == ['{"tasks":[]}']
    plain = [object(), event(), event(content='{"answer":2}')]
    assert await collect_chunks(MistralJSONSchemaHandler(), plain, asynchronous) == ['{"answer":2}']
    fenced = [event(content="```json\n"), *plain, event(content="\n```")]
    assert "".join(await collect_chunks(MistralMDJSONHandler(), fenced, asynchronous)) == '{"answer":2}'


def test_parallel_tool_request_and_response_support_multiple_models() -> None:
    handler = MistralToolsHandler()
    model = Iterable[Union[User, Answer]]
    original = {"messages": [{"role": "user", "content": "Extract all results"}]}

    returned_model, request = handler.prepare_request(cast(type[BaseModel], model), original)
    assert returned_model is not None
    parsed = list(
        handler.parse_response(
            response(
                tool_calls=[
                    tool_call("User", {"name": "Ada", "age": 36}, "user"),
                    tool_call("Answer", '{"answer": 42.0}', "answer"),
                ]
            ),
            returned_model,
            validation_context={"request_id": "parallel"},
            strict=True,
        )
    )

    assert returned_model == model
    assert [tool["function"]["name"] for tool in request["tools"]] == ["User", "Answer"]
    assert request["tool_choice"] == "any"
    assert "tools" not in original
    assert parsed == [User(name="Ada", age=36), Answer(answer=42.0)]
    with pytest.raises(ResponseParsingError, match="Unknown"):
        list(
            handler.parse_response(
                response(tool_calls=[tool_call("Unknown", {"ignored": True}, "unknown")]), returned_model
            )
        )


def test_tools_handler_survives_prose_response_without_tool_calls() -> None:
    # Models that ignore tool_choice="any" (or refuse) return a plain assistant
    # message with tool_calls=None. Parsing must raise a retryable
    # ResponseParsingError instead of TypeError, reask must fall back to a user
    # correction instead of iterating None, and the parallel generator must
    # yield nothing instead of crashing.
    handler = MistralToolsHandler()
    prose = response(content="I cannot call the tool for that.")

    with pytest.raises(ResponseParsingError, match="No tool calls found"):
        handler.parse_response(prose, User)

    reask_kwargs = handler.handle_reask(
        {"messages": [{"role": "user", "content": "Extract the user"}]}, prose, ValueError("age must be an int")
    )
    assert len(reask_kwargs["messages"]) == 3
    assert reask_kwargs["messages"][1]["role"] == "assistant"
    correction = reask_kwargs["messages"][-1]
    assert correction["role"] == "user"
    assert "age must be an int" in correction["content"]
    assert "Recall the function correctly" in correction["content"]

    parallel_model, _ = handler.prepare_request(
        cast(type[BaseModel], Iterable[Union[User, Answer]]),
        {"messages": [{"role": "user", "content": "Extract all results"}]},
    )
    assert parallel_model is not None
    with pytest.raises(ResponseParsingError, match="No tool calls"):
        handler.parse_response(prose, parallel_model)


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


def test_streaming_extension_receives_validation_context() -> None:
    handler = MistralJSONSchemaHandler()

    class StreamingAnswer(BaseModel):
        answer: float

        @classmethod
        def from_streaming_response(
            cls, completion: Iterable[Any], stream_extractor: Any, **kwargs: Any
        ) -> Iterable[StreamingAnswer]:
            assert kwargs["context"] == {"request_id": "extension"}
            assert kwargs["strict"] is True
            return [cls.model_validate_json(chunk) for chunk in stream_extractor(completion)]

    parsed_stream = handler._parse_streaming_response(
        StreamingAnswer, [event(content='{"answer": 2.5}')], {"request_id": "extension"}, True
    )
    assert parsed_stream == [StreamingAnswer(answer=2.5)]


@pytest.mark.parametrize("handler", [MistralToolsHandler(), MistralJSONSchemaHandler(), MistralMDJSONHandler()])
def test_mistral_parsers_reject_responses_without_choices(
    handler: MistralToolsHandler | MistralJSONSchemaHandler | MistralMDJSONHandler,
) -> None:
    empty_response = response(content='{"name":"Ada","age":36}')
    empty_response.choices = []

    with pytest.raises(ResponseParsingError, match="No choices in Mistral response") as exc:
        handler.parse_response(empty_response, User)
    assert exc.value.raw_response is empty_response


def test_mistral_message_conversion_and_pdf_rules() -> None:
    remote_pdf = PDF(source="https://example.test/report.pdf", data=None)
    messages = [{"role": "user", "content": ["Summarize", remote_pdf]}]

    tools_messages = MistralToolsHandler().convert_messages(messages)
    schema_messages = MistralJSONSchemaHandler().convert_messages(messages)
    markdown_messages = MistralMDJSONHandler().convert_messages(
        [{"role": "user", "content": "Summarize the report"}], autodetect_images=True
    )

    expected_pdf = {"type": "document_url", "document_url": "https://example.test/report.pdf"}
    assert tools_messages[0]["content"][1] == expected_pdf
    assert schema_messages[0]["content"][1] == expected_pdf
    assert markdown_messages == [{"role": "user", "content": "Summarize the report"}]
    assert pdf_to_mistral(remote_pdf) == expected_pdf
    with pytest.raises(ValueError, match="only supports document URLs"):
        pdf_to_mistral(PDF(source="/tmp/report.pdf", data="cGRm"))
    with pytest.raises(ValueError, match="only supports document URLs"):
        pdf_to_mistral(PDF(source="https://example.test/report.pdf", data="cGRm"))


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
