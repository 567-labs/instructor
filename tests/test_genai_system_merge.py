"""Test that from_genai merges system kwarg with system messages in history.

Regression test for https://github.com/instructor-ai/instructor/issues/3154
"""

from unittest.mock import MagicMock, patch

import pytest

from instructor.v2.providers.genai.handlers import GenAIHandlerBase


@pytest.fixture
def handler():
    mock_client = MagicMock()
    h = GenAIHandlerBase.__new__(GenAIHandlerBase)
    h.client = mock_client
    h.mode = MagicMock()
    return h


def test_system_kwarg_only(handler: GenAIHandlerBase):
    kwargs = {"system": "You are helpful."}
    result = handler._extract_system_instruction(kwargs)
    assert result == "You are helpful."
    assert "system" not in kwargs


def test_system_from_messages_only(handler: GenAIHandlerBase):
    kwargs = {
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hi"},
        ]
    }
    result = handler._extract_system_instruction(kwargs)
    assert result is not None
    assert "Be concise." in result


def test_system_kwarg_and_messages_merged(handler: GenAIHandlerBase):
    """When both system= and a system message exist, both should be kept."""
    kwargs = {
        "system": "You are a travel assistant.",
        "messages": [
            {"role": "system", "content": "Answer in English."},
            {"role": "user", "content": "Where to go?"},
        ],
    }
    result = handler._extract_system_instruction(kwargs)
    assert result is not None
    assert "travel assistant" in result
    assert "English" in result
    assert "system" not in kwargs


def test_no_system_anywhere(handler: GenAIHandlerBase):
    kwargs = {"messages": [{"role": "user", "content": "Hi"}]}
    result = handler._extract_system_instruction(kwargs)
    assert result is None or result == ""
