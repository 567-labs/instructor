"""HTTP 200 can mean a content filter removed the entire completion."""

from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any, cast

import pytest
from hypothesis import given, settings, strategies as st

from instructor.v2.core.errors import InstructorRetryException, ResponseParsingError
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.core.registry import mode_registry
from instructor.v2.core.retry import retry_sync_v2
from tests.coverage._openai import chat_completion, tool_call
from tests.v2._answers import Answer, User

CASES = [
    (Provider.OPENAI, Mode.TOOLS),
    (Provider.OPENAI, Mode.JSON),
    (Provider.OPENAI, Mode.JSON_SCHEMA),
    (Provider.OPENAI, Mode.MD_JSON),
    (Provider.PERPLEXITY, Mode.MD_JSON),
    (Provider.MISTRAL, Mode.TOOLS),
    (Provider.MISTRAL, Mode.JSON_SCHEMA),
    (Provider.MISTRAL, Mode.MD_JSON),
    (Provider.WRITER, Mode.TOOLS),
    (Provider.WRITER, Mode.JSON_SCHEMA),
    (Provider.WRITER, Mode.MD_JSON),
]


@pytest.mark.parametrize(("provider", "mode"), CASES, ids=[f"{p.value}-{m.value}" for p, m in CASES])
@given(prompt=st.text(max_size=20), attempts=st.integers(1, 4), shape=st.sampled_from(["empty", "absent", "null"]))
@settings(max_examples=14)
def test_missing_choice_never_erases_caller_turns_or_masks_the_parse_error(provider, mode, prompt, attempts, shape):
    """8da7a13f. Replay just the correction when no assistant turn exists."""
    if shape == "empty":
        raw = chat_completion()
        raw.choices.clear()
    else:
        raw = SimpleNamespace(choices=[object() if shape == "absent" else SimpleNamespace(message=None)])
    source = [dict(role="user", content=prompt)]
    seen = []

    def create(**kwargs):
        seen.append(kwargs["messages"])
        return raw

    with pytest.raises(InstructorRetryException) as err:
        retry_sync_v2(create, Answer, provider, mode, None, attempts - 1, (), dict(messages=source), True)
    assert source == [dict(role="user", content=prompt)]
    assert isinstance(err.value.__cause__, ResponseParsingError)
    failures = err.value.failed_attempts
    assert failures and len(failures) == len(seen) == err.value.n_attempts == attempts
    for index, (failure, turns) in enumerate(zip(failures, seen, strict=True)):
        assert failure.completion is raw and isinstance(failure.exception, ResponseParsingError)
        assert turns[0] == source[0] and len(turns) == index + 1
        assert all(m["role"] == "user" and "No " in m["content"] for m in turns[1:])


def test_mistral_replays_a_usable_tool_call():
    handlers = mode_registry.get_handlers(Provider.MISTRAL, Mode.TOOLS)
    kwargs = {"messages": [{"role": "user", "content": "hi"}]}
    raw = chat_completion(tool_calls=[tool_call("Answer", {"wrong": True})])
    result = handlers.reask_handler(kwargs, raw, ValueError("boom"))
    assert [m["role"] for m in result["messages"]] == ["user", "assistant", "tool"]


@pytest.mark.parametrize("provider,mode", [*CASES, (Provider.OPENAI, Mode.PARALLEL_TOOLS)])
def test_missing_choices_or_message_identifies_original_response_and_mode(provider, mode):
    parser = mode_registry.get_handlers(provider, mode).response_parser
    model = cast(Any, Iterable[User | Answer]) if mode is Mode.PARALLEL_TOOLS else User
    if provider is Provider.MISTRAL:
        from tests.coverage._mistral import response

        empty = response(content="ignored")
        empty.choices.clear()
    else:
        empty = SimpleNamespace(choices=[])
    provider_name = {Provider.MISTRAL: "Mistral", Provider.WRITER: "Writer"}.get(provider, "OpenAI")
    for raw, missing in (
        (object(), "choices"),
        (empty, "choices"),
        (SimpleNamespace(choices=[SimpleNamespace(message=None)]), "message"),
    ):
        with pytest.raises(ResponseParsingError, match=f"No {missing} in {provider_name} response") as error:
            parser(raw, model)
        assert error.value.raw_response is raw
        assert error.value.mode == (mode.name if provider is Provider.MISTRAL else mode.value)
