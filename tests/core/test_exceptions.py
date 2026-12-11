"""Exception identity, diagnostics, chaining and pickle compatibility."""

import pickle
from copy import deepcopy
from json import JSONDecodeError
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import pytest
from hypothesis import given, settings, strategies as st

import instructor
import instructor.core.exceptions as public
from instructor.v2.core import errors
from tests.coverage._streams import resolve
from tests.v2._answers import Value

ATTEMPTS = [public.FailedAttempt(1, ValueError("bad"), "partial")]
DIAGNOSTICS: dict[str, Any] = {
    "last_completion": "done",
    "messages": [{"role": "user", "content": "hi"}],
    "n_attempts": 2,
    "total_usage": 30,
    "create_kwargs": {"model": "m"},
    "failed_attempts": ATTEMPTS,
}

BUDGETS = (public.TokenBudgetError, public.TokenBudgetExceeded, public.TokenUsageUnavailableError)
VALUE_ERRORS = (public.ResponseParsingError, public.AsyncValidationError, public.MultimodalError)
CASES = [
    (public.InstructorError("bad"), "bad", {}),
    (public.ClientError("client"), "client", {}),
    (public.ConfigurationError("config"), "config", {}),
    (public.ValidationError("invalid"), "invalid", {}),
    (public.ProviderError("openai", "down", failed_attempts=ATTEMPTS), "openai: down", {"provider": "openai"}),
    (public.IncompleteOutputException(last_completion="x"), "incomplete due to a max_tokens", {"last_completion": "x"}),
    (public.InstructorRetryException("retry", **DIAGNOSTICS), "retry", DIAGNOSTICS),
    *((cls("budget", budget=10, **DIAGNOSTICS), "budget", {**DIAGNOSTICS, "budget": 10}) for cls in BUDGETS),
    (
        public.ModeError("bad", "openai", ["tools", "json"]),
        "Invalid mode 'bad' for provider 'openai'. Valid modes: tools, json",
        {"mode": "bad", "provider": "openai", "valid_modes": ["tools", "json"]},
    ),
    (
        public.ResponseParsingError("parse", mode="tools", raw_response="raw"),
        "parse (mode: tools)",
        {"mode": "tools", "raw_response": "raw"},
    ),
    (public.AsyncValidationError("async", errors=[ValueError("x")]), "async", {"errors": [ValueError("x")]}),
    (
        public.MultimodalError("bad", content_type="image", file_path="a.png"),
        "bad (content_type: image, file: a.png)",
        {"content_type": "image", "file_path": "a.png"},
    ),
]


@pytest.mark.parametrize(("error", "text", "attrs"), CASES, ids=[type(e).__name__ for e, _, _ in CASES])
def test_public_errors_keep_their_type_message_and_metadata_when_pickled(error, text, attrs):
    assert type(error) is getattr(errors, type(error).__name__)
    restored = pickle.loads(pickle.dumps(error))
    assert type(restored) is type(error) and restored.args == error.args
    assert str(error) == str(restored) and text in str(restored)
    with pytest.raises(public.InstructorError) as caught:
        raise restored
    assert caught.value is restored
    # Nested exceptions compare by identity.
    assert repr(vars(restored)) == repr(vars(error))
    for name, value in attrs.items():
        assert repr(getattr(restored, name)) == repr(value)


@pytest.mark.parametrize("cls", VALUE_ERRORS)
def test_value_error_handlers_keep_retry_diagnostics(cls):
    error = cls.from_exception(RuntimeError("bad"), failed_attempts=ATTEMPTS)
    with pytest.raises(ValueError) as caught:
        raise error
    assert isinstance(caught.value, public.InstructorError)
    assert caught.value.failed_attempts is ATTEMPTS


@given(
    st.lists(
        st.sampled_from([ValueError, KeyError, RuntimeError, public.ValidationError, JSONDecodeError]), max_size=10
    )
)
def test_failed_attempts_keep_their_order_and_are_rendered_once(kinds):
    """21ccf32c, b7980360, c5c19fab, 870e2c80. Exhaustion retains original causes."""
    history = []
    for n, kind in enumerate(kinds, 1):
        label = f"failure[{n}]"
        cause = kind(label, "", 0) if kind is JSONDecodeError else kind(label)
        history.append(public.FailedAttempt(n, cause, f"completion[{n}]"))
    error = public.InstructorRetryException("done", n_attempts=len(history), total_usage=0, failed_attempts=history)
    assert error.failed_attempts is history
    text = str(error)
    if not history:
        assert text == "done"
        return
    assert text.startswith("<failed_attempts>")
    assert text.endswith("</failed_attempts>\n\n<last_exception>\n    done\n</last_exception>")
    for n, attempt in enumerate(history, 1):
        assert type(attempt.exception) is kinds[n - 1]
        assert text.count(f'number="{n}"') == text.count(f"failure[{n}]") == text.count(f"completion[{n}]") == 1
    positions = [text.index(f'number="{a.attempt_number}"') for a in history]
    assert positions == sorted(positions)


@pytest.mark.parametrize("cls", [public.InstructorError, public.ValidationError, public.ConfigurationError])
@given(message=st.text())
def test_chaining_preserves_the_cause_and_attached_history(cls, message):
    """ff9d88f0, 64a156d3, d14fc545. Public aliases, error conversion and catch types survive wrapping."""
    ordinary = cls.from_exception(RuntimeError(message))
    assert ordinary.failed_attempts is None and str(ordinary) == message
    with pytest.raises(public.InstructorError) as caught:
        raise cls.from_exception(ordinary, failed_attempts=ATTEMPTS) from ordinary
    assert caught.value.__cause__ is ordinary and caught.value.failed_attempts is ATTEMPTS


@given(st.integers(0, pickle.HIGHEST_PROTOCOL), st.integers(1, 8))
def test_cyclic_attempts_keep_their_identity_after_copy_and_pickle(protocol, count):
    nodes = [public.InstructorError("root") for _ in range(count)]
    for i, node in enumerate(nodes):
        node.failed_attempts = [public.FailedAttempt(1, nodes[(i + 1) % count])]
    root = nodes[0]
    for copy in (deepcopy(root), pickle.loads(pickle.dumps(root, protocol))):
        assert copy is not root and str(copy) == str(root)
        assert "..." in str(copy) and "root" in str(copy)
        link = copy
        for _ in nodes:
            assert isinstance(link, public.InstructorError) and link.failed_attempts
            link = link.failed_attempts[0].exception
        assert link is copy


def test_legacy_pickle_constructor_still_accepts_inline_state():
    error = errors._restore_instructor_error(public.InstructorRetryException, ("failure",), DIAGNOSTICS)
    assert type(error) is public.InstructorRetryException
    assert error.args == ("failure",) and error.failed_attempts == ATTEMPTS


@settings(max_examples=8)
@given(retries=st.integers(0, 20))
async def test_patching_a_client_preserves_truncation_errors(asynchronous, retries):
    """5e8e2d57, #2273. Never wrap or retry an exception raised by the client."""
    error = public.IncompleteOutputException(last_completion=object())
    send = (AsyncMock if asynchronous else Mock)(side_effect=error)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=send)))
    assert instructor.patch(cast(Any, client)) is client
    with pytest.raises(public.IncompleteOutputException) as caught:
        await resolve(
            client.chat.completions.create(response_model=Value, messages=[], max_retries=retries), asynchronous
        )
    assert caught.value is error
    send.assert_called_once()
