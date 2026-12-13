"""#1856. Decode and field errors must both reach the validation retry policy."""

from unittest.mock import Mock

import pytest
from hypothesis import given, strategies as st
from pydantic import ValidationError

from instructor import Mode, patch
from instructor.core.exceptions import InstructorRetryException
from tests.coverage._openai import chat_completion
from tests.v2._answers import Value


@pytest.mark.parametrize("template,kind", [('{"value": %d', "json_invalid"), ('{"wrong": %d}', "missing")])
@given(n=st.integers(), retries=st.integers(0, 6), strict=st.booleans())
def test_retry_history_keeps_every_decode_or_validation_failure(template, kind, n, retries, strict):
    """df8be829. Each unsuccessful request keeps its own completion and failure."""
    reply = chat_completion(content=template % n)
    sdk = Mock()
    send = sdk.chat.completions.create
    send.return_value = reply
    client = patch(sdk, mode=Mode.JSON)
    with pytest.raises(InstructorRetryException) as failure:
        client.chat.completions.create(response_model=Value, messages=[], max_retries=retries, strict=strict)

    error = failure.value
    attempts = error.failed_attempts
    assert attempts is not None
    assert len(attempts) == error.n_attempts == send.call_count == retries + 1
    for index, attempt in enumerate(attempts, 1):
        assert attempt.attempt_number == index
        assert attempt.completion is reply
        assert isinstance(attempt.exception, ValidationError)
        assert attempt.exception.errors()[0]["type"] == kind
