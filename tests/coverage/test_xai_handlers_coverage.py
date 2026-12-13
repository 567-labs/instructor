"""Offline coverage for the xAI v2 request, retry, and response handlers."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import given, strategies as st

pytest.importorskip("xai_sdk")

from pydantic import BaseModel, ValidationError
from xai_sdk import chat

from instructor.v2.providers.xai import handlers
from tests.coverage._streams import collect_chunks


class Answer(BaseModel):
    """A numeric answer returned by Grok."""

    answer: float


def _tool_call(name: str, arguments: dict[str, Any] | str | None, tool_id: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(id=tool_id, function=SimpleNamespace(name=name, arguments=arguments))


def _chunk(*, content: str | None = None, tool_calls: list[Any] | None = None, wrapped: bool = True) -> SimpleNamespace:
    event = SimpleNamespace(delta=SimpleNamespace(content=content, tool_calls=tool_calls))
    return SimpleNamespace(choices=[event]) if wrapped else event


@given(text=st.text())
def test_client_and_legacy_requests_preserve_native_messages_and_schema(text: str):
    roles = ("user", "assistant", "system", "tool")
    messages = [{"role": role, "content": text} for role in roles]
    expected = [make(chat.text(text)) for make in (chat.user, chat.assistant, chat.system)]
    expected.append(chat.tool_result(text))
    request = dict(messages=messages, max_retries=3, context={}, hooks=object(), temperature=0)
    clean = dict(messages=messages, x_messages=expected, temperature=0)
    assert handlers.handle_xai_json(Answer, request.copy()) == (Answer, clean)
    assert handlers.handle_xai_tools(None, request.copy()) == (None, clean)
    model, kwargs = handlers.handle_xai_tools(Answer, request.copy())
    function = kwargs.pop("tool").function
    assert (model, kwargs) == (Answer, clean)
    assert (function.name, function.description) == ("Answer", Answer.__doc__)
    assert json.loads(function.parameters) == Answer.model_json_schema()


def test_messages_reject_unsupported_content_and_roles():
    for role, content in (("user", ["bad"]), ("user", [{"type": "image_url", "image_url": "bad"}]), ("tool", [])):
        with pytest.raises(ValueError, match="Only string content"):
            handlers._convert_messages([{"role": role, "content": content}])
    with pytest.raises(ValueError, match="Unsupported role: developer"):
        handlers._convert_messages([{"role": "developer", "content": "rules"}])


@given(answer=st.text(), reason=st.text())
def test_legacy_and_parallel_reasks_preserve_the_failed_response(answer, reason):
    response = SimpleNamespace(text=answer)
    error = ValueError(reason)
    original = {"messages": []}
    retry = handlers.reask_xai_json(original, response, error)
    assert retry is not original
    assert retry["messages"] is original["messages"]
    (user,) = retry["messages"]
    assert user["role"] == "user"
    assert str(response) in user["content"]
    assert f"Validation Errors found:\n{reason}" in user["content"]
    for reask in (handlers.reask_xai_tools, handlers.XAIParallelToolsHandler().handle_reask):
        retry = reask(original, response, error)
        assert retry is not original
        assistant, user = retry["messages"][-2:]
        assert assistant == {"role": "assistant", "content": str(response)}
        assert user["role"] == "user"
        assert f"Validation Error found:\n{reason}" in user["content"]


@pytest.mark.parametrize("ref", [None, "call-1"])
async def test_identified_and_anonymous_cumulative_tool_deltas(asynchronous, ref):
    chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=None)]),
        _chunk(tool_calls=[SimpleNamespace(id="ignored", function=None)]),
        _chunk(tool_calls=[_tool_call("Answer", '{"answer":', ref)]),
        _chunk(tool_calls=[_tool_call("Answer", '{"answer": 4', ref)]),
        _chunk(tool_calls=[_tool_call("Answer", '{"answer": 4.0}', "call-2")]),
    ]
    chunks.append(chunks[-1])
    result = await collect_chunks(handlers.XAIToolsHandler(), chunks, asynchronous)
    assert "".join(result) == '{"answer": 4.0}'


async def test_content_and_fences_in_xai_streams(asynchronous):
    plain = [SimpleNamespace(delta=None)]
    plain.extend(_chunk(content=text, wrapped=False) for text in [None, '{"answer": ', "5.0}"])
    assert "".join(await collect_chunks(handlers.XAIJSONSchemaHandler(), plain, asynchronous)) == '{"answer": 5.0}'
    fenced = [_chunk(content=t) for t in ("Result:\n```json\n", '{"answer": 6.0}', "\n```")]
    assert not await collect_chunks(handlers.XAIParallelToolsHandler(), fenced, asynchronous)


def test_schema_rejects_refusals_and_unparsed_pairs():
    parse = handlers.XAIJSONSchemaHandler().parse_response
    assert parse(SimpleNamespace(content=['{"answer":16.0}']), Answer, strict=True).answer == 16
    for raw in (SimpleNamespace(refusal="declined"), SimpleNamespace(content={"answer": 4}), (object(), {"answer": 4})):
        with pytest.raises(ValueError, match="Could not parse xAI response"):
            parse(raw, Answer)
    with pytest.raises(ValidationError, match="answer"):
        handlers.XAIMDJSONHandler().parse_response(
            SimpleNamespace(text='```json\n{"answer":"bad"}\n```'), Answer, strict=True
        )


@pytest.mark.parametrize("kind", ["missing", "empty", "image"])
@given(text=st.text())
def test_markdown_instructions_preserve_native_system_blocks(kind, text):
    url = "https://example.org/input.png"
    image = {"type": "image_url", "image_url": {"url": url, "detail": "high"}}
    blocks = [{"type": "text", "text": text}, image]
    messages = {
        "missing": [],
        "empty": [dict(role="system", content=[])],
        "image": [dict(role="system", content=blocks)],
    }
    _, request = handlers.XAIMDJSONHandler().prepare_request(Answer, {"messages": messages[kind]})
    first, last = request["messages"]
    assert (first["role"], last["role"]) == ("system", "user")
    assert "```json codeblock" in last["content"]
    content = first["content"]
    instruction = content[0]["text"] if isinstance(content, list) else content
    assert "json_schema" in instruction
    assert blocks[0]["text"] == text
    sent = handlers._convert_messages(request["messages"])[0]
    assert sent.content[0].text == instruction
    assert "Return your answer as JSON" in instruction
    if kind == "image":
        assert instruction.startswith(text)
        assert content[1] == image
        assert sent.content[1] == chat.image(url, detail="high")
        assert blocks[0]["text"] == text


@pytest.mark.parametrize("field", ["choices", "outputs"])
@given(text=st.text(), reason=st.sampled_from((0, 1, 2, 3)))
def test_xai_stream_wire_rename_preserves_content_and_stop_reason(field: str, text: str, reason: int):
    from instructor.v2.core.errors import IncompleteOutputException

    handler = handlers.XAIJSONSchemaHandler()
    outputs = [
        SimpleNamespace(delta=SimpleNamespace(role=5, content="tool result"), finish_reason=1),
        SimpleNamespace(delta=SimpleNamespace(role=2, content=text), finish_reason=reason),
    ]
    chunk = SimpleNamespace(**{field: outputs})
    events = handler.extract_streaming_json([chunk])
    if text:
        assert next(events) == text
    if reason in (1, 2):
        with pytest.raises(IncompleteOutputException) as exc:
            next(events)
        assert exc.value.last_completion is chunk
    else:
        assert list(events) == []
