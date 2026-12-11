"""Preserve message boundaries and metadata across legacy helper APIs."""

from copy import deepcopy
from itertools import groupby
from typing import Any

import pytest
from hypothesis import example, given, strategies as st

from instructor.core.retry import extract_messages
from instructor.utils import (
    SystemMessage,
    combine_system_messages,
    extract_system_messages,
    get_message_content,
    merge_consecutive_messages,
    transform_to_gemini_prompt,
    update_genai_kwargs,
)

roles = st.sampled_from(["user", "assistant", "system"])
text = st.text(max_size=24)


def block(value: str) -> SystemMessage:
    return {"type": "text", "text": value}


@example([])
@given(st.one_of(*(st.lists(st.tuples(roles, text, typed), max_size=20) for typed in (st.just(False), st.booleans()))))
def test_merge_preserves_the_order_of_plain_and_mixed_runs(turns):
    messages = [{"role": r, "content": [block(v)] if typed else v} for r, v, typed in turns]
    before = deepcopy(messages)
    structured = any(typed for _, _, typed in turns)
    expected = []
    for role, group in groupby(turns, key=lambda turn: turn[0]):
        parts = [value for _, value, _ in group]
        expected.append({"role": role, "content": list(map(block, parts)) if structured else "\n\n".join(parts)})
    result = merge_consecutive_messages(messages)
    assert result == expected == merge_consecutive_messages(result)
    assert messages == before


@example(["x"] * 2000, "name", "helper")
@given(st.lists(text, min_size=1, max_size=12), st.sampled_from(["name", "tool_call_id"]), text)
def test_message_runs_stop_at_metadata(run, field, value):
    """4af8aa45, f6781717, e8239301. Preserve protocol metadata, order, and empty strings."""
    role = "user" if field == "name" else "assistant"
    messages = [{"role": role, "content": part} for part in run]
    boundary = {"role": role, "content": "", field: value}
    request = [*messages, boundary, *messages]
    original = deepcopy(request)
    merged = {"role": role, "content": "\n\n".join(run)}
    assert merge_consecutive_messages(request) == [merged, boundary, merged]
    assert request == original


@given(st.lists(text, min_size=1, max_size=8))
def test_calls_and_replies_remain_paired_even_with_null_content(ids):
    calls = [{"role": "assistant", "content": None, "tool_calls": [{"id": key}]} for key in ids]
    replies = [{"role": "tool", "content": "ok", "tool_call_id": key} for key in ids]
    result = merge_consecutive_messages([*calls, *replies])
    assert [m["tool_calls"][0]["id"] for m in result[: len(ids)]] == ids
    assert [m["tool_call_id"] for m in result[len(ids) :]] == ids


@pytest.mark.parametrize("message", [None, {}, {"role": "user"}, {"content": None}, {"content": ""}, {"content": []}])
def test_empty_content_has_one_empty_part(message):
    assert get_message_content(message) == [""]


@given(text)
def test_message_content_returns_a_separate_list(value):
    parts: Any = [block(value)]
    copy = get_message_content({"role": "user", "content": parts})
    assert copy == parts and copy is not parts
    assert get_message_content({"role": "user", "content": value}) == [value]


@given(st.lists(st.tuples(roles, text), max_size=12))
def test_gemini_hoists_system_text_and_preserves_turns(turns):
    messages: Any = [{"role": role, "content": v} for role, v in turns]
    result = transform_to_gemini_prompt(messages)
    preamble = "\n\n".join(v for role, v in turns if role == "system" and v)
    dialog = [(role, v) for role, v in turns if role != "system"]
    if preamble:
        assert result[0]["parts"].pop(0) == f"*{preamble}*"
        if not dialog:
            assert result.pop() == {"role": "user", "parts": []}
    assert result == [{"role": "model" if r == "assistant" else r, "parts": [v]} for r, v in dialog]
    assert [(m["role"], m["content"]) for m in messages] == turns


native = st.fixed_dictionaries(
    {"type": st.just("text"), "text": text}, optional={"cache_control": st.just({"type": "ephemeral"})}
)
system = text | st.lists(native, max_size=4)


@given(existing=st.none() | system, new=system)
def test_system_message_composition_preserves_cache_control_and_ignores_other_turns(existing, new):
    """da537a6d. Merge explicit and inline instructions without losing a cache marker."""

    def blocks(value):
        return [block(value)] if isinstance(value, str) else value or []

    before = deepcopy((existing, new))
    parts = blocks(existing) + blocks(new)
    if existing is None:
        expected = new
    elif isinstance(existing, str) and isinstance(new, str):
        expected = existing + "\n\n" + new
    else:
        expected = parts
    assert combine_system_messages(existing, new) == expected
    unrelated = [{"role": "user", "content": "request"}, {"role": "assistant", "content": "ok"}]
    assert extract_system_messages([]) == extract_system_messages(unrelated) == []
    turns = [{"role": "system", "content": existing}, *unrelated, {"role": "system", "content": new}]
    assert extract_system_messages(turns) == (blocks(existing) if existing else []) + (blocks(new) if new else [])
    assert (existing, new) == before


def test_invalid_system_message_is_rejected():
    invalid: Any = 123
    with pytest.raises(ValueError):
        combine_system_messages(invalid, "new")


histories = ["messages", "contents", "chat_history"]


@given(st.dictionaries(st.sampled_from(histories), st.lists(text, max_size=4)))
def test_retry_history_prefers_the_first_present_key_even_when_empty(request):
    assert extract_messages(request) == next((request[key] for key in histories if key in request), [])


@given(st.lists(roles, max_size=100))
def test_only_system_extraction_needs_to_scan_history(turns):
    class History(list):
        scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

    history = History({"role": role, "content": "x"} for role in turns)
    for key in histories:
        assert extract_messages({key: history}) is history
    assert update_genai_kwargs({"messages": history, "max_tokens": 1}, {}) == {"max_output_tokens": 1}
    assert history.scans == 0
    assert extract_system_messages(history) == [block("x")] * turns.count("system")
    assert history.scans == 1
