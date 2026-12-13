"""HTTP 200 can mean a content filter removed the entire completion."""

from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
from hypothesis import given, settings, strategies as st

from instructor.v2.core.errors import InstructorRetryException, ResponseParsingError
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.core.registry import mode_registry
from instructor.v2.core.retry import retry_sync_v2
from tests._models import turn
from tests.v2._answers import Answer, User, sdk_response

CASES = [
    (provider, mode)
    for provider in (Provider.OPENAI, Provider.MISTRAL, Provider.WRITER)
    for mode in (Mode.TOOLS, Mode.JSON_SCHEMA, Mode.MD_JSON)
] + [(Provider.OPENAI, Mode.JSON), (Provider.PERPLEXITY, Mode.MD_JSON)]


def empty_reply(provider=Provider.OPENAI):
    reply = sdk_response(provider, [], text="ignored")
    reply.choices.clear()
    return reply


@pytest.mark.parametrize("provider,mode", CASES, ids=[f"{p.value}-{m.value}" for p, m in CASES])
@given(
    prompt=st.text(max_size=20),
    attempts=st.integers(1, 4),
    raw=st.one_of(
        st.builds(empty_reply),
        st.builds(lambda: SimpleNamespace(choices=[object()])),
        st.builds(lambda: SimpleNamespace(choices=[SimpleNamespace(message=None)])),
    ),
)
@settings(max_examples=14)
def test_missing_choice_never_erases_caller_turns_or_masks_the_parse_error(provider, mode, prompt, attempts, raw):
    """8da7a13f. Replay just the correction when no assistant turn exists."""
    source = turn(prompt)
    create = Mock(spec_set=[], return_value=raw)
    with pytest.raises(InstructorRetryException) as err:
        retry_sync_v2(create, Answer, provider, mode, None, attempts - 1, (), dict(messages=source), True)
    seen = [call.kwargs["messages"] for call in create.call_args_list]
    assert source == turn(prompt)
    assert isinstance(err.value.__cause__, ResponseParsingError)
    failures = err.value.failed_attempts
    assert failures is not None
    assert len(failures) == len(seen) == err.value.n_attempts == attempts
    for index, (failure, turns) in enumerate(zip(failures, seen, strict=True)):
        assert failure.completion is raw
        assert isinstance(failure.exception, ResponseParsingError)
        assert (turns[0], len(turns)) == (source[0], index + 1)
        assert all(m["role"] == "user" and "No " in m["content"] for m in turns[1:])


@pytest.mark.parametrize("provider,mode", [*CASES, (Provider.OPENAI, Mode.PARALLEL_TOOLS)])
def test_missing_choices_or_message_identifies_original_response_and_mode(provider, mode):
    parser = mode_registry.get_handlers(provider, mode).response_parser
    model = cast(Any, Iterable[User | Answer]) if mode is Mode.PARALLEL_TOOLS else User
    expected_mode = mode.name if provider is Provider.MISTRAL else mode.value
    provider_name = {Provider.MISTRAL: "Mistral", Provider.WRITER: "Writer"}.get(provider, "OpenAI")
    for raw, missing in (
        (object(), "choices"),
        (empty_reply(provider), "choices"),
        (SimpleNamespace(choices=[]), "choices"),
        (SimpleNamespace(choices=[object()]), "message"),
        (SimpleNamespace(choices=[SimpleNamespace(message=None)]), "message"),
    ):
        with pytest.raises(ResponseParsingError, match=f"No {missing} in {provider_name} response") as error:
            parser(raw, model)
        assert error.value.raw_response is raw
        assert error.value.mode == expected_mode
