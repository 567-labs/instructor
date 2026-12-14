"""Focused offline coverage for the Bedrock v2 client and handlers."""

from __future__ import annotations

import base64
from threading import get_ident
from typing import Any
from unittest.mock import Mock

import pytest
from botocore.client import BaseClient
from hypothesis import given, strategies as st

from instructor import Provider
from instructor.v2.core.client import AsyncInstructor, Instructor
from instructor.v2.core.errors import ResponseParsingError
from instructor.v2.core.remote import MAX_IMAGE_BYTES, RemoteContent
from instructor.v2.providers.bedrock import client as bedrock_client
from instructor.v2.providers.bedrock.handlers import (
    _extract_bedrock_text,
    _extract_bedrock_tool_input,
    _normalize_bedrock_image_format,
    _openai_image_part_to_bedrock,
    _prepare_bedrock_converse_kwargs_internal,
    _to_bedrock_content_items,
    handle_bedrock_json,
    reask_bedrock_tools,
)
from tests._models import Answer
from tests.coverage._bedrock import tool_response
from tests.coverage._streams import resolve


def _tool_response(value: Any, *, name: str = "Answer") -> dict[str, Any]:
    return tool_response({"value": value}, name=name)


async def test_bedrock_converse_wire_format_and_thread_ownership(asynchronous):
    calls = []
    caller = get_ident()

    def converse(**kwargs):
        assert (get_ident() != caller) == asynchronous
        calls.append(kwargs)
        return _tool_response(7)

    client = BaseClient.__new__(BaseClient)
    vars(client)["converse"] = converse
    wrapped = bedrock_client.from_bedrock(client, async_client=asynchronous, model="anthropic.claude-test")
    assert type(wrapped) is (AsyncInstructor if asynchronous else Instructor)
    assert wrapped.provider is Provider.BEDROCK
    result = wrapped.create(Answer, [{"role": "user", "content": "Give me seven"}], max_retries=1)
    assert (await resolve(result, asynchronous)).model_dump() == {"value": 7}
    spec = {
        "name": "Answer",
        "description": "Correctly extracted `Answer` with all the required parameters with correct types",
        "inputSchema": {"json": Answer.model_json_schema()},
    }
    [request] = calls
    assert request == {
        "modelId": "anthropic.claude-test",
        "messages": [{"role": "user", "content": [{"text": "Give me seven"}]}],
        "toolConfig": {"tools": [{"toolSpec": spec}], "toolChoice": {"tool": {"name": "Answer"}}},
    }


@pytest.mark.parametrize("fields", [{}, {"content": []}, {"content": [{"text": "not a tool"}]}])
def test_tools_reask_without_tool_invocation_adds_plain_correction(fields: dict[str, Any]) -> None:
    question = {"role": "user", "content": [{"text": "extract"}]}
    original = {"messages": [question]}
    assistant = {"role": "assistant", **fields}
    result = reask_bedrock_tools(original, {"output": {"message": assistant}}, ValueError("value is required"))
    hint = (
        "Validation Error due to no tool invocation:\nvalue is required\nRecall the function correctly, fix the errors"
    )
    assert result["messages"] == [question, assistant, {"role": "user", "content": [{"text": hint}]}]
    assert original["messages"] == [question]


@pytest.mark.parametrize(
    ("part", "message"),
    [
        ({"type": "image_url", "image_url": {}}, "image_url.url is required"),
        ({"type": "image_url", "image_url": {"url": "data:image/png;base64"}}, "Invalid data URL"),
        ({"type": "image_url", "image_url": {"url": "data:image/png,abc"}}, "Only base64 data URLs are supported"),
        ({"type": "image_url", "image_url": {"url": "s3://bucket/image.png"}}, "Unsupported image_url scheme"),
    ],
)
def test_openai_image_conversion_rejects_invalid_inputs(part: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _openai_image_part_to_bedrock(part)


@given(st.binary(max_size=80), st.booleans())
def test_bedrock_image_data_is_lossless_with_or_without_a_filename(data, named):
    header = 'name="scan.png"' if named else "charset=utf-8;name=scan"
    url = f"data:;{header};base64,{base64.b64encode(data).decode()}"
    part = _openai_image_part_to_bedrock({"image_url": {"url": url}})
    assert part == {"image": {"format": "png" if named else "jpeg", "source": {"bytes": data}}}


@pytest.mark.parametrize("kind", ["png", "gif", "webp", "jpg", "jpeg", "pjpeg", "unknown", ""])
def test_bedrock_image_formats(kind):
    expected = kind if kind in {"png", "gif", "webp"} else "jpeg"
    for mime in (kind or None, kind, f"image/{kind}", f" IMAGE/X-{kind.upper()} "):
        assert _normalize_bedrock_image_format(mime) == expected


def test_only_explicit_image_conversion_fetches_remote_content(monkeypatch):
    url = "https://images.example.com/sample.png"
    data = b"\x89PNG\r\n\x1a\n"
    fetch = Mock(return_value=RemoteContent(data, "image/png", url))
    monkeypatch.setattr("instructor.v2.providers.bedrock.handlers.fetch_remote_content", fetch)
    image = {"url": url}
    content = [{"type": "input_text", "text": "Describe."}, {"type": "image_url", "image_url": image}]
    messages = [{"role": "user", "content": content}]
    expected = [{"text": "Describe."}, {"image": {"format": "png", "source": {"bytes": data}}}]
    with pytest.raises(ValueError, match="Unsupported image_url scheme"):
        _prepare_bedrock_converse_kwargs_internal({"messages": messages})
    fetch.assert_not_called()
    assert _to_bedrock_content_items(content) == expected
    fetch.assert_called_once_with(url, max_bytes=MAX_IMAGE_BYTES, timeout=30)
    image["url"] = "data:image/png;base64," + base64.b64encode(data).decode()
    content[0]["type"] = "text"
    prepared = _prepare_bedrock_converse_kwargs_internal({"messages": messages, "max_tokens": 256, "top_p": 0.9})
    assert prepared["messages"] == [{"role": "user", "content": expected}]
    assert prepared["inferenceConfig"] == {"maxTokens": 256, "topP": 0.9}
    assert fetch.call_count == 1


@given(st.text(max_size=40), st.binary(max_size=40))
def test_native_blocks_keep_cache_and_reasoning_signatures(text, signature):
    native = [
        {"cachePoint": {"type": "default"}},
        {"image": {"format": "png", "source": {"bytes": signature}}},
        {"document": {"format": "pdf", "source": {"bytes": signature}}},
        {"reasoningContent": {"redactedContent": signature}},
        {"reasoningContent": {"reasoningText": {"text": text}}},
        {"text": text},
    ]
    assert _to_bedrock_content_items([*native, text]) == [*native, {"text": text}]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ([{"type": "audio", "audio": "..."}], "Unsupported OpenAI-style part type"),
        ([{"text": 3}], "Unsupported dict content"),
        ([17], "Unsupported content part"),
    ],
)
def test_content_conversion_rejects_unsupported_parts(content: list[Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _to_bedrock_content_items(content)


@given(st.lists(st.text(max_size=30), max_size=5), st.integers(0, 100))
def test_system_and_config_without_turns(texts, percent):
    """1436d873. Preserve each native system block when no conversation was supplied."""
    blocks = [{"text": text} for text in texts]
    options = {"model": "model-a", "temperature": percent / 100, "system": blocks}
    prepared = _prepare_bedrock_converse_kwargs_internal(options)
    expected = {"modelId": "model-a", "inferenceConfig": {"temperature": percent / 100}}
    assert prepared == (dict(expected, messages=[], system=blocks) if blocks else expected)


@pytest.mark.parametrize("alias", ["stop", "stop_sequences", "stopSequences"])
@given(word=st.text(max_size=25), n=st.integers(1, 100))
def test_stop_and_camel_case_aliases_keep_native_options(alias, word, n):
    native = {"temperature": 0.1}
    extra = {"top_k": 7, "custom": "keep"}
    turns = ["already serialized", {"role": "user", "content": "go"}]
    options = {
        alias: word if alias == "stop" else [word],
        "maxTokens": n,
        "topP": 0.2,
        "temperature": 0.7,
        "inferenceConfig": native,
        "top_k": n,
        "additionalModelRequestFields": extra,
        "messages": turns,
    }
    assert _prepare_bedrock_converse_kwargs_internal(options) == {
        "inferenceConfig": dict(native, maxTokens=n, topP=0.2, stopSequences=[word]),
        "additionalModelRequestFields": extra,
        "messages": [turns[0], {"role": "user", "content": [{"text": "go"}]}],
    }
    assert native == {"temperature": 0.1} and extra["top_k"] == 7


def test_unset_stop_is_dropped():
    assert _prepare_bedrock_converse_kwargs_internal({"stop": None}) == {}


def test_prepare_converse_rejects_non_string_system_message() -> None:
    with pytest.raises(ValueError, match="System message content must be a string"):
        _prepare_bedrock_converse_kwargs_internal({"messages": [{"role": "system", "content": [{"text": "nested"}]}]})


def test_json_request_appends_schema_instruction_to_existing_system_message() -> None:
    model, result = handle_bedrock_json(Answer, {"messages": [{"role": "system", "content": "Keep answers exact"}]})

    assert model is Answer
    assert result["messages"] == []
    assert result["system"][0] == {"text": "Keep answers exact"}
    assert "parsed objects in json" in result["system"][1]["text"]
    assert '"value"' in result["system"][1]["text"]


def test_json_request_rejects_invalid_native_system_shape() -> None:
    with pytest.raises(ValueError, match="system must be a list of SystemMessage"):
        handle_bedrock_json(Answer, {"system": "not-a-list", "messages": []})


def test_response_extractors_accept_text_object_and_reject_bad_tool_shapes() -> None:
    class TextResponse:
        text = '{"value": 5}'

    assert _extract_bedrock_text(TextResponse()) == '{"value": 5}'
    with pytest.raises(ResponseParsingError, match="no text attribute found"):
        _extract_bedrock_text(object())
    with pytest.raises(ResponseParsingError, match="expected dict response"):
        _extract_bedrock_tool_input(object(), Answer)
    with pytest.raises(ResponseParsingError, match="Tool name mismatch"):
        _extract_bedrock_tool_input(_tool_response(5, name="Other"), Answer)
    with pytest.raises(ResponseParsingError, match="No tool use found"):
        _extract_bedrock_tool_input({"output": {"message": {"content": [{"text": "plain response"}]}}}, Answer)
