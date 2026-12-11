"""Coverage for shared v2 JSON, message, mode, template, and usage helpers."""

from __future__ import annotations

import builtins
import json
import logging
import threading
import warnings
from typing import Any

import pytest
from google.genai import types as gm
from hypothesis import example, given, strategies as st
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion_message import FunctionCall

from instructor import Instructor
from instructor.v2.core import mode as mode_module, usage
from instructor.v2.core.json import (
    extract_json_from_codeblock,
    extract_json_from_stream,
    extract_json_from_stream_async,
)
from instructor.v2.core.messages import dump_message, merge_consecutive_messages
from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from instructor.v2.core.templating import handle_templating, process_message
from tests.coverage._streams import async_items

pytestmark = pytest.mark.unit


def test_extract_json_from_codeblock_recovers_after_unclosed_object() -> None:
    content = 'broken {"incomplete": true then {"name":"Ada"} suffix'

    assert extract_json_from_codeblock(content) == '{"name":"Ada"}'


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (["prose with `one tick ", '{"value":1}'], '{"value":1}'),
        (["```json\n`not a fence\n", '{"value":1}'], '{"value":1}'),
        (["```json\n", '{"value":1', "\n```"], '{"value":1\n'),
        (["```json\n", '{"value":1', "`continued", "}"], '{"value":1continued}'),
        (["prefix ", '{"value":'], '{"value":'),
    ],
)
async def test_both_json_streams_handle_partial_fences_and_incomplete_json(chunks, expected):
    assert "".join(extract_json_from_stream(chunks)) == expected
    assert "".join([part async for part in extract_json_from_stream_async(async_items(chunks))]) == expected


@given(st.none() | st.text(max_size=50), st.text(max_size=50), st.booleans())
def test_dump_preserves_text_and_refusals_before_legacy_calls(content, name, blocks):
    """03f2f795, a5ea6e5c. Always emit content and distinguish text, refusal and unrelated blocks."""
    call = FunctionCall(name="lookup", arguments=json.dumps({"name": name}))
    prefix = content or ""
    if blocks:
        parts = [
            {"type": "text", "text": prefix},
            {"type": "refusal", "refusal": name},
            {"type": "image_url"},
            "ignored",
        ]
        msg = ChatCompletionMessage.model_construct(
            role="assistant", content=parts, function_call=call, tool_calls=None
        )
        with pytest.warns(UserWarning, match="Pydantic serializer warnings"):
            reply = dump_message(msg)
        prefix += name
    else:
        reply = dump_message(ChatCompletionMessage(role="assistant", content=content, function_call=call))
    assert reply == {"role": "assistant", "content": prefix + json.dumps(call.model_dump())}


@given(st.lists(st.text(max_size=20), max_size=16))
@example([])
@example(["line"] * 10)
def test_mixed_message_runs_keep_the_tail_without_mutating_its_source(lines):
    """40fc8c8e. A caller-owned list can be the first or last content in a run."""
    tail = [{"type": "text", "text": "describe this"}]
    image = {"type": "image", "source": "image-1"}
    messages = [dict(role="user", content=item) for item in (*lines, tail, image)]
    expected = [*({"type": "text", "text": line} for line in lines), *tail, image]
    (merged,) = merge_consecutive_messages(messages)
    assert merged == {"role": "user", "content": expected}
    merged["content"].clear()
    assert tail == [{"type": "text", "text": "describe this"}]


@given(st.sets(st.sampled_from(list(Mode))))
def test_mode_classification_is_complete_and_each_caller_owns_its_set(removed):
    """7bbf5954. GenAI and both Responses protocols belong to the tool modes."""
    tools, json_modes, parallel = Mode.tool_modes(), Mode.json_modes(), Mode.parallel_modes()
    assert parallel <= tools
    assert tools | json_modes == set(Mode) - {Mode.DECISIONS}
    assert tools & json_modes == {Mode.MISTRAL_STRUCTURED_OUTPUTS, Mode.OPENROUTER_STRUCTURED_OUTPUTS}
    assert {Mode.GENAI_TOOLS, Mode.RESPONSES_TOOLS, Mode.RESPONSES_TOOLS_WITH_INBUILT_TOOLS} <= tools
    assert {Mode.JSON, Mode.JSON_SCHEMA, Mode.ANTHROPIC_JSON} <= json_modes
    for group, getter in ((tools, Mode.tool_modes), (json_modes, Mode.json_modes), (parallel, Mode.parallel_modes)):
        reference = set(group)
        group.difference_update(removed)
        assert getter() == reference


@given(st.lists(st.sampled_from([Mode.TOOLS, Mode.JSON, Mode.FUNCTIONS, Mode.ANTHROPIC_REASONING_TOOLS]), max_size=32))
def test_only_use_of_a_deprecated_mode_warns_and_only_once(modes):
    """00db8623, 1056881f, 932e81fb. Warn once at the caller when a legacy mode is used."""
    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings(record=True) as caught:
        patch.setattr(mode_module, "_deprecated_modes_warned", set())
        warnings.simplefilter("always")
        for mode in modes:
            if mode is Mode.ANTHROPIC_REASONING_TOOLS:
                Mode.warn_anthropic_reasoning_tools_deprecation()
            else:
                Instructor(None, lambda: None, mode)
    messages = {
        Mode.FUNCTIONS: "Mode.FUNCTIONS is deprecated",
        Mode.ANTHROPIC_REASONING_TOOLS: "Use Mode.TOOLS instead",
    }
    expected = [messages[m] for m in dict.fromkeys(modes) if m in messages]
    for warning, expected_text in zip(caught, expected, strict=True):
        assert warning.category is DeprecationWarning and expected_text in str(warning.message)
        assert warning.filename == __file__


@given(
    st.text(alphabet="aZø中{}", max_size=25),
    st.binary(max_size=100),
    st.sampled_from([Provider.GENAI, Provider.VERTEXAI]),
)
def test_google_templates_preserve_signed_and_binary_parts(name: str, data: bytes, provider: Provider) -> None:
    """c9246bae, 35ec30c2, f536202e. Render user text without rewriting opaque parts."""
    text = "Hello {{ name }}!"
    message = gm.Content(
        role="user",
        parts=[
            gm.Part.from_text(text=text),
            gm.Part.from_bytes(data=data, mime_type="application/octet-stream"),
            gm.Part(text=text, thought_signature=data),
        ],
    )
    (result,) = handle_templating({"contents": [message]}, Mode.TOOLS, provider, {"name": name})["contents"]
    assert isinstance(result, gm.Content) and result.role == "user" and result.parts and message.parts
    assert message.parts[0].text == text and result.parts[0].text == f"Hello {name}!"
    assert all(result.parts[i] is message.parts[i] for i in (1, 2))


def test_process_message_leaves_unknown_message_shape_unchanged() -> None:
    message = {"role": "user", "attachments": [{"id": "file-1"}]}

    assert process_message(message, {"name": "Ada"}, Provider.OPENAI) is message


@pytest.mark.parametrize("kwargs", [[], {}, {"messages": []}, {"contents": []}])
def test_handle_templating_accepts_empty_message_shapes(kwargs: Any) -> None:
    result = handle_templating(kwargs, Mode.TOOLS, provider=Provider.OPENAI, context={"name": "Ada"})

    assert result == kwargs
    assert result is not kwargs


@given(st.text(alphabet="AéΩ🪁012", min_size=1, max_size=20))
@example("Ada")
def test_templates_preserve_opaque_metadata_and_the_entire_input(name):
    guard = threading.Lock()

    def envelopes(text):
        turn = {"role": "user", "content": f"Hello {text}", "metadata": {"guard": guard}}
        block = {"type": "text", "text": f"Nested {text}", "metadata": {"guard": guard}}
        turns = [turn, {"role": "user", "content": [block, guard]}, {"parts": [f"Part {text}", guard]}]
        history = [{"message": f"Previous {text}", "metadata": {"guard": guard}}]
        return [
            (Provider.OPENAI, {"messages": turns}),
            (Provider.OPENAI, {"messages": [], "contents": [turn]}),
            (Provider.COHERE, {"message": f"Hello {text}", "chat_history": history}),
        ]

    requests = envelopes("{{ name }}")
    rendered = [(p, handle_templating(req, Mode.TOOLS, p, {"name": name})) for p, req in requests]
    assert rendered == envelopes(name)
    assert requests == envelopes("{{ name }}")


def test_update_total_usage_accepts_missing_response() -> None:
    total_usage = CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)

    assert usage.update_total_usage(None, total_usage) is None


def test_update_total_usage_tolerates_missing_optional_anthropic_support(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class Response:
        usage = {"input_tokens": 2, "output_tokens": 3}

    real_import = builtins.__import__

    def import_without_anthropic_usage(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "instructor.v2.providers.anthropic.usage":
            raise ImportError("anthropic usage support is unavailable")
        return real_import(name, *args, **kwargs)

    response = Response()
    monkeypatch.setattr(builtins, "__import__", import_without_anthropic_usage)
    caplog.set_level(logging.DEBUG, logger="instructor")

    total_usage = CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)

    assert usage.update_total_usage(response, total_usage) is response
    assert "No compatible response.usage found" in caplog.text
