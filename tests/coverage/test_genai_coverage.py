"""Offline behavior coverage for the Google GenAI v2 provider."""

from __future__ import annotations

import base64
import importlib
import json
import sys
from types import SimpleNamespace
from typing import Any, ClassVar, cast
from unittest.mock import Mock, call, patch

import pytest
from google.genai import Client, types
from hypothesis import given, settings, strategies as st
from pydantic import BaseModel

from instructor._types import TypeForm
from instructor.v2.core.errors import ClientError, IncompleteOutputException, ModeError, ResponseParsingError
from instructor.v2.core.mode import Mode
from instructor.v2.core.multimodal import Audio, Image, PDFWithGenaiFile
from instructor.v2.core.providers import Provider
from instructor.v2.dsl.iterable import IterableBase
from instructor.v2.dsl.parallel import ParallelBase
from instructor.v2.dsl.partial import Partial, PartialBase
from instructor.v2.dsl.simple_type import AdapterBase
from instructor.v2.providers.genai import client as genai_client, handlers, multimodal
from tests.coverage._streams import async_items, collect_chunks, collect_items


class Answer(BaseModel):
    answer: int


def test_invalid_client_and_mode(monkeypatch):
    monkeypatch.setattr(genai_client, "Client", SimpleNamespace)
    with pytest.raises(ClientError, match="Got: object"):
        genai_client.from_genai(cast(Client, object()))
    with pytest.raises(ModeError) as error:
        genai_client.from_genai(cast(Client, SimpleNamespace()), mode=Mode.JSON_SCHEMA)
    assert error.value.provider == Provider.GENAI.value and error.value.mode == Mode.JSON_SCHEMA.value
    assert {Mode.TOOLS.value, Mode.JSON.value} <= set(error.value.valid_modes)


def test_missing_google_sdk_and_adapter_are_recoverable(monkeypatch):
    package = importlib.import_module("instructor.v2.providers.genai")
    try:
        with monkeypatch.context() as ctx:
            ctx.setitem(sys.modules, "google.genai", None)
            assert importlib.reload(genai_client).Client is None
            with pytest.raises(ClientError, match="google-genai is not installed"):
                genai_client.from_genai(cast(Client, object()))
            with pytest.raises(ImportError, match="google-genai package is required"):
                multimodal._types()
            ctx.setitem(sys.modules, genai_client.__name__, None)
            assert importlib.reload(package).from_genai is None
    finally:
        importlib.reload(genai_client)
        importlib.reload(package)
    assert genai_client.Client is Client and package.from_genai is genai_client.from_genai


@given(st.booleans(), st.text(min_size=1, max_size=24))
@settings(max_examples=20)
def test_correction_prefers_the_candidate_with_a_call(tools, feedback):
    prose = types.Content(role="model", parts=[types.Part(text="thinking")])
    tool = types.Content(role="model", parts=[types.Part.from_function_call(name="Answer", args={"answer": "bad"})])
    previous = (types.Content(role="user", parts=[types.Part(text="How many?")]),) if tools else ()
    candidates = [None, prose, tool] if tools else [None, prose]
    response = SimpleNamespace(candidates=[SimpleNamespace(content=c) for c in candidates])
    options = {"contents": previous or None}
    *history, model, correction = handlers.reask_genai_tools(options, response, ValueError(feedback))["contents"]
    assert history == list(previous) and options["contents"] is (previous or None)
    assert model is (tool if tools else prose) and correction.role == "user"
    [part] = correction.parts
    if previous:
        assert history[0] is previous[0] and part.function_response.name == "Answer"
        assert feedback in part.function_response.response["error"]
    else:
        assert feedback in part.text and "Recall the function correctly" in part.text


def completion_for(*parts: types.Part) -> types.GenerateContentResponse:
    turn = types.Content(role="model", parts=list(parts))
    return types.GenerateContentResponse(candidates=[types.Candidate(content=turn)])


@given(st.text(min_size=1, max_size=30), st.text(max_size=20))
async def test_google_text_fallback_excludes_thoughts_and_propagates_sdk_errors(asynchronous, value, thought):
    """11ed2eae. Metadata-only end events cannot hide truncation or unrelated SDK errors."""

    class Chunk:
        candidates = completion_for(types.Part(text=thought, thought=True), types.Part(text=value)).candidates
        failure: type[Exception] = ValueError

        @property
        def text(self):
            raise self.failure("cannot read text")

    handler = handlers.GenAIStructuredOutputsHandler()
    chunk = Chunk()
    assert await collect_chunks(handler, [object(), chunk], asynchronous) == [value]
    chunk.candidates = [types.Candidate(finish_reason=types.FinishReason.STOP)]
    assert await collect_chunks(handler, [chunk], asynchronous, require_complete=True) == []
    chunk.candidates = [types.Candidate(finish_reason=types.FinishReason.MAX_TOKENS)]
    with pytest.raises(IncompleteOutputException):
        await collect_chunks(handler, [chunk], asynchronous, require_complete=True)
    chunk.failure = RuntimeError
    with pytest.raises(RuntimeError, match="cannot read text"):
        await collect_chunks(handler, [chunk], asynchronous)
    chunk.failure = ValueError
    chunk.candidates = completion_for(types.Part(thought=True, text=thought)).candidates
    with pytest.raises(ValueError, match="cannot read text"):
        await collect_chunks(handler, [chunk], asynchronous)


@settings(max_examples=30)
@given(value=st.integers(), signature=st.binary(max_size=32), count=st.integers(0, 5))
async def test_genai_call_keeps_signature_and_ignores_thoughts(asynchronous, value, signature, count):
    """61c2663b, cc7a4953. Keep the original signed turn for the retry."""
    call = types.Part.from_function_call(name="Answer", args={"answer": value})
    call.thought_signature = signature
    parts = [types.Part(text=str(i), thought=True) for i in range(count)]
    response = completion_for(*parts, call)
    handler = handlers.GenAIToolsHandler()
    parsed = handler.parse_response(response, Answer, strict=True)
    assert parsed == Answer(answer=value)
    assert parsed._raw_response is response
    retry = handler.handle_reask({}, response, ValueError("invalid"))
    previous, correction = retry["contents"]
    assert previous.parts[-1].thought_signature == signature
    assert correction.parts[0].function_response.name == "Answer"
    chunks = [object(), SimpleNamespace(candidates=[]), response]
    assert await collect_chunks(handler, chunks, asynchronous) == [json.dumps({"answer": value})]


@pytest.mark.parametrize("names", [[], ["Wrong"], ["Answer", "Answer"]])
def test_genai_invalid_calls_remain_retryable(names):
    response = completion_for(*(types.Part.from_function_call(name=n, args={"answer": 1}) for n in names))
    for bad in (response, types.GenerateContentResponse(), object()):
        with pytest.raises(ResponseParsingError) as err:
            handlers.parse_genai_tools(Answer, bad)
        assert isinstance(err.value, AssertionError)
        assert err.value.raw_response is bad


def test_genai_stream_selects_one_declared_call():
    from instructor.v2.core.tools import submitted_tool

    model = Partial[Answer]
    correct = types.Part.from_function_call(name=model.__name__, args={"answer": 2})
    foreign = types.Part.from_function_call(name="Other", args={"answer": 1})
    google = handlers.GenAIToolsHandler()
    assert google.parse_response(completion_for(foreign, correct), model).answer == 2
    _, request = google.prepare_request(model, {"stream": True})
    assert submitted_tool(request) == model.__name__
    assert list(google.parse_response([completion_for(foreign, correct)], model, stream=True))[-1].answer == 2
    with pytest.raises(ResponseParsingError):
        list(google.parse_response([completion_for(correct, correct)], model, stream=True))


class StreamIterable(BaseModel, IterableBase):
    tasks: list[Answer]
    task_type: ClassVar[TypeForm[Any] | None] = Answer


def test_handler_base_request_and_response_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    base = handlers.GenAIHandlerBase(mode=Mode.JSON)
    kwargs = {"keep": True}

    assert base._extract_system_instruction({}) is None
    assert base._wrap_streaming_model(None, stream=True) is None
    wrapped_model = base._wrap_streaming_model(Answer, stream=True)
    assert wrapped_model is not None
    assert issubclass(wrapped_model, PartialBase)
    assert base.handle_reask(kwargs, None, ValueError("bad")) == kwargs
    assert base.handle_reask(kwargs, None, ValueError("bad")) is not kwargs
    assert base.parse_response("raw", None) == "raw"
    with pytest.raises(NotImplementedError):
        base.prepare_request(Answer, {})

    partial = base.parse_response(
        [SimpleNamespace(text='{"answer":'), SimpleNamespace(text=" 3}")], Partial[Answer], stream=True
    )
    assert isinstance(partial, list) and partial[-1] == Answer(answer=3)

    iterable_result = StreamIterable(tasks=[Answer(answer=1), Answer(answer=2)])
    monkeypatch.setattr(handlers, "parse_genai_structured_outputs", lambda *_args, **_kwargs: iterable_result)
    assert base.parse_response(object(), Answer) == [Answer(answer=1), Answer(answer=2)]

    parallel_result = [Answer(answer=3)]
    monkeypatch.setattr(handlers, "parse_genai_structured_outputs", lambda *_args, **_kwargs: parallel_result)
    parallel_model = cast(type[BaseModel], ParallelBase(Answer))
    assert base.parse_response(object(), parallel_model) is parallel_result

    class AnswerAdapter(AdapterBase):
        content: int

    monkeypatch.setattr(handlers, "parse_genai_structured_outputs", lambda *_args, **_kwargs: AnswerAdapter(content=4))
    assert base.parse_response(object(), AnswerAdapter) == 4


async def test_json_arrays_are_streamed(asynchronous):
    events = [SimpleNamespace(text='[{"answer": 1}, {"answer": 2}]')]
    result = handlers.GenAIStructuredOutputsHandler().parse_response(
        async_items(events) if asynchronous else events, StreamIterable, stream=True, is_async=asynchronous
    )
    assert await collect_items(result, asynchronous) == [Answer(answer=1), Answer(answer=2)]


@pytest.mark.parametrize("image_type", [Image, SimpleNamespace])
def test_multimodal_encodes_gcs_image_and_audio(image_type):
    image = image_type(
        source="gs://bucket/image.png", media_type="image/png", data=base64.b64encode(b"png-bytes").decode()
    )
    audio = Audio(source="recording.wav", media_type="audio/wav", data="d2F2LWJ5dGVz")

    image_part = multimodal.image_to_genai(image)
    audio_part = multimodal.audio_to_genai(audio)

    assert image_part.inline_data.data == b"png-bytes"
    assert image_part.inline_data.mime_type == "image/png"
    assert audio_part.inline_data.data == b"wav-bytes"
    assert audio_part.inline_data.mime_type == "audio/wav"
    audio.data = None
    with pytest.raises(TypeError, match="Audio data is missing"):
        audio.to_genai()


@given(st.integers(0, 6), st.integers(0, 6), st.sampled_from(["active", "failed", "unnamed"]))
def test_pdf_polling_releases_its_client_at_the_first_terminal_state(polls, limit, final):
    pending = types.File(name="files/1", state=types.FileState.PROCESSING)
    terminal = {
        "active": types.File(
            state=types.FileState.ACTIVE, name="files/1", uri="gs://ready", mime_type="application/pdf"
        ),
        "failed": types.File(state=types.FileState.FAILED, name="files/1"),
        "unnamed": types.File(state=types.FileState.PROCESSING),
    }[final]
    files = [pending] * polls + [terminal]
    client = Mock()
    client.files.upload.return_value, *queue = files
    client.files.get.side_effect = queue
    with patch("google.genai.Client", return_value=client), patch("time.sleep") as sleep:
        upload = PDFWithGenaiFile.from_new_genai_file
        if polls > limit:
            with pytest.raises(Exception, match="Max retries reached"):
                upload("input.pdf", 3, limit)
        elif final == "active":
            assert upload("input.pdf", 3, limit) == PDFWithGenaiFile(source="gs://ready")
        else:
            message = "processing failed" if final == "failed" else "without a file name"
            with pytest.raises(ValueError, match=message):
                upload("input.pdf", 3, limit)
    steps = min(polls, limit)
    assert sleep.call_args_list == [call(3)] * steps
    assert client.mock_calls == [
        call.files.upload(file="input.pdf"),
        *[call.files.get(name="files/1")] * steps,
        call.close(),
    ]


def test_extract_multimodal_content_preserves_uploaded_files() -> None:
    uploaded = types.File(name="files/ready", uri="gs://bucket/ready.pdf", mime_type="application/pdf")

    result = multimodal.extract_multimodal_content([uploaded])

    assert result == [uploaded]
    assert result[0] is uploaded
