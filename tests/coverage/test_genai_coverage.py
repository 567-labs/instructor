"""Offline behavior coverage for the Google GenAI v2 provider."""

from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import Mock, call, patch

import pytest
from google.genai import types
from hypothesis import given, settings, strategies as st
from pydantic import BaseModel

from instructor._types import TypeForm
from instructor.v2.core.errors import IncompleteOutputException, ResponseParsingError
from instructor.v2.core.mode import Mode
from instructor.v2.core.multimodal import Audio, Image, PDFWithGenaiFile
from instructor.v2.dsl.iterable import IterableBase
from instructor.v2.dsl.parallel import ParallelBase
from instructor.v2.dsl.partial import Partial, PartialBase
from instructor.v2.dsl.simple_type import ModelAdapter
from instructor.v2.providers.genai import handlers, multimodal, utils
from tests.coverage._streams import collect_chunks, parse_stream
from tests.v2._answers import genai_response


class Answer(BaseModel):
    answer: int


@pytest.mark.parametrize("reask", [utils.reask_genai_tools, handlers.GenAIToolsHandler().handle_reask])
@given(st.booleans(), st.text(min_size=1, max_size=24))
@settings(max_examples=20)
def test_correction_prefers_the_candidate_with_a_call(reask, tools, feedback):
    prose = types.Content(role="model", parts=[types.Part(text="thinking")])
    tool = types.Content(role="model", parts=[types.Part.from_function_call(name="Answer", args={"answer": "bad"})])
    question = types.Content(role="user", parts=[types.Part(text="How many?")])
    candidates, previous = ([None, prose, tool], (question,)) if tools else ([None, prose], None)
    response = SimpleNamespace(candidates=[SimpleNamespace(content=c) for c in candidates])
    options = {"contents": previous}
    *history, model, correction = reask(options, response, ValueError(feedback))["contents"]
    assert options["contents"] is previous
    assert model is candidates[-1]
    assert correction.role == "user"
    [part] = correction.parts
    if tools:
        (original,) = history
        assert original is question
        assert part.function_response.name == "Answer"
        assert feedback in part.function_response.response["error"]
        return
    assert not history
    assert feedback in part.text
    assert "Recall the function correctly" in part.text


@given(st.text(min_size=1, max_size=30), st.text(max_size=20))
async def test_google_text_fallback_excludes_thoughts_and_propagates_sdk_errors(asynchronous, value, thought):
    """11ed2eae. Metadata-only end events cannot hide truncation or unrelated SDK errors."""

    class Chunk:
        candidates = genai_response(types.Part(text=thought, thought=True), types.Part(text=value)).candidates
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
    chunk.candidates = genai_response(types.Part(thought=True, text=thought)).candidates
    with pytest.raises(ValueError, match="cannot read text"):
        await collect_chunks(handler, [chunk], asynchronous)


@settings(max_examples=30)
@given(value=st.integers(), signature=st.binary(max_size=32), count=st.integers(0, 5))
async def test_genai_call_keeps_signature_and_ignores_thoughts(asynchronous, value, signature, count):
    """61c2663b, cc7a4953. Keep the original signed turn for the retry."""
    call = types.Part.from_function_call(name="Answer", args={"answer": value})
    call.thought_signature = signature
    parts = [types.Part(text=str(i), thought=True) for i in range(count)]
    response = genai_response(*parts, call)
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
    response = genai_response(*(types.Part.from_function_call(name=n, args={"answer": 1}) for n in names))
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
    assert google.parse_response(genai_response(foreign, correct), model).answer == 2
    _, request = google.prepare_request(model, {"stream": True})
    assert submitted_tool(request) == model.__name__
    for alias in (False, True):
        config = request["config"].model_dump(by_alias=alias, exclude_none=True)
        assert submitted_tool({"config": config}) == model.__name__
    assert list(google.parse_response([genai_response(foreign, correct)], model, stream=True))[-1].answer == 2
    with pytest.raises(ResponseParsingError):
        list(google.parse_response([genai_response(correct, correct)], model, stream=True))


class StreamIterable(BaseModel, IterableBase):
    tasks: list[Answer]
    task_type: ClassVar[TypeForm[Any] | None] = Answer


def test_handler_base_request_and_response_paths() -> None:
    base = handlers.GenAIHandlerBase(mode=Mode.JSON)
    kwargs = {"keep": True}

    assert base._extract_system_instruction({}) is None
    assert base._wrap_streaming_model(None, stream=True) is None
    wrapped_model = base._wrap_streaming_model(Answer, stream=True)
    assert wrapped_model is not None
    assert issubclass(wrapped_model, PartialBase)
    retry = base.handle_reask(kwargs, None, ValueError("bad"))
    assert retry == kwargs
    assert retry is not kwargs
    assert base.parse_response("raw", None) == "raw"
    with pytest.raises(NotImplementedError):
        base.prepare_request(Answer, {})

    partial = base.parse_response(
        [SimpleNamespace(text='{"answer":'), SimpleNamespace(text=" 3}")], Partial[Answer], stream=True
    )
    assert isinstance(partial, list)
    assert partial[-1] == Answer(answer=3)
    assert base._finalize_parsed_result(ParallelBase(Answer), None, partial) is partial


@pytest.mark.parametrize(
    "model,payload,expected",
    [
        (StreamIterable, {"tasks": [{"answer": 1}, {"answer": 2}]}, [Answer(answer=1), Answer(answer=2)]),
        (ModelAdapter[int], {"content": 4}, 4),
    ],
)
def test_genai_json_unwraps_envelopes(model, payload, expected):
    reply = genai_response(types.Part(text=json.dumps(payload)))
    assert handlers.GenAIStructuredOutputsHandler().parse_response(reply, model) == expected


async def test_json_arrays_are_streamed(asynchronous):
    events = [SimpleNamespace(text='[{"answer": 1}, {"answer": 2}]')]
    handler = handlers.GenAIStructuredOutputsHandler()
    result = await parse_stream(handler, StreamIterable, events, asynchronous, stream=True, is_async=asynchronous)
    assert result == [Answer(answer=1), Answer(answer=2)]


@pytest.mark.parametrize("image_type", [Image, SimpleNamespace])
def test_multimodal_encodes_gcs_image_and_audio(image_type):
    image = image_type(source="gs://bucket/image.png", media_type="image/png", data="cG5nLWJ5dGVz")
    audio = Audio(source="recording.wav", media_type="audio/wav", data="d2F2LWJ5dGVz")
    assert multimodal.image_to_genai(image) == types.Part.from_bytes(data=b"png-bytes", mime_type="image/png")
    assert multimodal.audio_to_genai(audio) == types.Part.from_bytes(data=b"wav-bytes", mime_type="audio/wav")
    audio.data = None
    with pytest.raises(TypeError, match="Audio data is missing"):
        audio.to_genai()


@given(st.integers(0, 6), st.integers(0, 6), st.sampled_from(["active", "failed", "unnamed"]))
def test_pdf_polling_releases_its_client_at_the_first_terminal_state(polls, limit, final):
    pending = types.File(name="files/1", state=types.FileState.PROCESSING)
    ready = types.File(state=types.FileState.ACTIVE, name="files/1", uri="gs://ready", mime_type="application/pdf")
    failed = types.File(state=types.FileState.FAILED, name="files/1")
    unnamed = types.File(state=types.FileState.PROCESSING)
    terminal, expected = {
        "active": (ready, nullcontext()),
        "failed": (failed, pytest.raises(ValueError, match="processing failed")),
        "unnamed": (unnamed, pytest.raises(ValueError, match="without a file name")),
    }[final]
    if polls > limit:
        expected = pytest.raises(Exception, match="Max retries reached")

    client = Mock()
    client.files.upload.return_value, *client.files.get.side_effect = [pending] * polls + [terminal]
    with patch("google.genai.Client", return_value=client), patch("time.sleep") as sleep, expected:
        assert PDFWithGenaiFile.from_new_genai_file("input.pdf", 3, limit) == PDFWithGenaiFile(source="gs://ready")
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
