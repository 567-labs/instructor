"""These adapter tests also run without the optional xAI SDK."""

from types import SimpleNamespace

import pytest
from hypothesis import given, strategies as st

from instructor import Mode, Provider
from instructor.v2.core.errors import ClientError, ModeError
from instructor.v2.core.registry import mode_registry
from instructor.v2.providers.xai import client, handlers
from instructor.v2.providers.xai.handlers import XAIMDJSONHandler, XAIToolsHandler
from tests.coverage._streams import collect_chunks, partition
from tests.v2._answers import Answer


def test_schema_keeps_the_raw_sdk_response():
    parsed, raw = Answer(answer=42), object()
    parse = mode_registry.get_handlers(Provider.XAI, Mode.JSON_SCHEMA).response_parser
    assert parse((raw, parsed), Answer) is parsed and vars(parsed)["_raw_response"] is raw


@given(st.text(), st.booleans())
def test_prompt_retains_caller_system_text_and_user_turn(text, system):
    user = {"role": "user", "content": "answer"}
    turns = [{"role": "system", "content": text}, user] if system else [user]
    _, request = XAIMDJSONHandler().prepare_request(Answer, {"messages": turns})
    head, tail, instruction = request["messages"]
    assert "```json" in instruction["content"]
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
    monkeypatch.setattr(handlers, "xchat", SimpleNamespace(**chat, text=tag("text"), tool_result=tag("tool")))
    messages = [{"role": role, "content": role} for role in [*roles, "tool"]]
    assert handlers._convert_messages(messages) == [(r, ("text", r)) for r in roles] + [("tool", "tool")]
    with pytest.raises(ValueError, match="Only string content"):
        handlers._convert_messages([{"role": "user", "content": []}])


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
    assert await collect_chunks(XAIToolsHandler(), events, asynchronous) == [*parts, '{"ok": true}']
