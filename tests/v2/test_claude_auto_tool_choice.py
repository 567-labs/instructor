"""Models that refuse a forced tool_choice, per Anthropic's tool-use docs."""

from __future__ import annotations

import pytest

from instructor.v2.providers.claude import requires_auto_tool_choice


@pytest.mark.parametrize(
    "model",
    [
        "claude-opus-5-5",
        "claude-opus-5-6",
        "claude-sonnet-5-6",
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-mythos-5-2",
        "claude-opus-5.6",
        "anthropic/claude-opus-5-6",
        "claude-sonnet-5-6-20260601",
    ],
)
def test_models_that_refuse_a_forced_tool_use_auto_tool_choice(model: str) -> None:
    assert requires_auto_tool_choice(model, None) is True


@pytest.mark.parametrize(
    "model",
    ["claude-opus-5-4", "claude-sonnet-5-1", "claude-haiku-4-5", "gpt-5"],
)
def test_other_models_keep_the_requested_tool_choice(model: str) -> None:
    assert requires_auto_tool_choice(model, None) is False


def test_adaptive_thinking_always_uses_auto_tool_choice() -> None:
    assert requires_auto_tool_choice("claude-haiku-4-5", {"type": "adaptive"}) is True
