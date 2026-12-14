"""Google responses stopped at the token limit must not validate using field defaults."""

from enum import IntEnum
from types import SimpleNamespace

import pytest

from instructor.v2.providers.genai.utils import is_truncated_at_max_tokens


class FinishReason(IntEnum):
    STOP = 1
    MAX_TOKENS = 2
    SAFETY = 3


@pytest.mark.parametrize("reason", [*FinishReason, None, "MAX_TOKENS", "FinishReason.MAX_TOKENS", "STOP"])
def test_finish_reasons_follow_the_provider_spelling(reason):
    response = SimpleNamespace(candidates=[SimpleNamespace(finish_reason=reason)])
    assert is_truncated_at_max_tokens(response) == (
        reason in (FinishReason.MAX_TOKENS, "MAX_TOKENS", "FinishReason.MAX_TOKENS")
    )
    assert not is_truncated_at_max_tokens(None)
    assert not is_truncated_at_max_tokens(SimpleNamespace(candidates=[]))
