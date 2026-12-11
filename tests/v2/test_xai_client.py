"""These adapter tests also run without the optional xAI SDK."""

from types import SimpleNamespace

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel

from instructor import Mode
from instructor.v2.core.errors import ClientError, ModeError
from instructor.v2.providers.xai import client
from tests.coverage._streams import async_items, collect_items, partition


class Answer(BaseModel):
    answer: float


def test_schema_and_raw_response():
    assert client._get_model_schema(object()) == {}
    assert client._get_model_name(object()) == "Model"
    turns = [{"role": "system", "content": "Be precise"}, {"role": "user", "content": "Explain"}]
    assert client._add_md_json_instructions(turns, object()) == turns
    data = {"answer": 8}
    assert client._finalize_parsed_response(data, object()) is data
    assert client._get_model_schema(Answer)["properties"]["answer"]["type"] == "number"
    assert client._get_model_schema(object) == {}
    assert client._get_model_name(Answer) == "Answer"
    assert client._get_model_name(object) == "object"
    parsed, raw = Answer(answer=42), object()
    assert client._finalize_parsed_response(parsed, raw) is parsed
    assert vars(parsed)["_raw_response"] is raw


@given(st.text(), st.booleans())
def test_prompt_retains_caller_system_text_and_user_turn(text, system):
    user = {"role": "user", "content": "answer"}
    turns = [{"role": "system", "content": text}, user] if system else [user]
    head, tail = client._add_md_json_instructions(turns, Answer)
    assert head["role"] == "system" and "Schema:" in head["content"]
    assert head["content"].startswith((text + "\n\n" if text and system else "") + "Return your answer as JSON")
    assert tail == user and (not system or turns[0]["content"] == text)


@given(st.sampled_from([Mode.TOOLS, Mode.MD_JSON, Mode.JSON_SCHEMA, Mode.PARALLEL_TOOLS]), st.booleans())
def test_missing_sdk_classes_produce_actionable_errors(mode, missing_sync):
    """0bf0937f. Loading the module is safe without xai-sdk. Only use requires it."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(vars(client), "SyncClient" if missing_sync else "AsyncClient", None)
        with pytest.raises(ClientError, match=r"instructor\[xai\]"):
            client.from_xai(object(), mode=mode)  # ty: ignore[no-matching-overload]
    with pytest.raises(ModeError):
        client.from_xai(object(), mode=Mode.ANTHROPIC_JSON)  # ty: ignore[no-matching-overload]


def test_native_chat_constructors_are_replaceable(monkeypatch):
    def tag(role):
        return lambda text: (role, text)

    roles = ["user", "assistant", "system"]
    chat = {role: tag(role) for role in roles}
    monkeypatch.setattr(client, "xchat", SimpleNamespace(**chat, text=tag("text"), tool_result=tag("tool")))
    messages = [{"role": role, "content": role} for role in [*roles, "tool"]]
    assert client._convert_messages(messages) == [(r, ("text", r)) for r in roles] + [("tool", "tool")]
    with pytest.raises(ValueError, match="Only string content"):
        client._convert_messages([{"role": "user", "content": []}])


@given(text=st.text(max_size=24), cuts=st.lists(st.integers(0, 100), max_size=10))
async def test_cumulative_arguments_produce_only_new_suffixes(asynchronous, text, cuts):
    """Missing, empty and duplicate events must never reset an unfinished native call."""
    import json

    def event(data, ref=None):
        call = SimpleNamespace(id=ref, function=SimpleNamespace(arguments=data))
        return SimpleNamespace(tool_calls=[call]), None

    parts = [p for p in partition(json.dumps({"text": text}), cuts) if p]
    prefix = ""
    events = [event(None)]
    for part in parts:
        prefix += part
        events.extend([event(prefix, "first"), event(""), event(prefix, "second")])
    events.append(event({"ok": True}))
    chunks = (
        client._aiter_tool_call_arg_deltas(async_items(events))
        if asynchronous
        else client._iter_tool_call_arg_deltas(events)
    )
    assert await collect_items(chunks, asynchronous) == [*parts, '{"ok": true}']
