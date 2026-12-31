import pytest

from instructor.cache import make_cache_key


@pytest.mark.parametrize(
    "option",
    [
        {"system": "be terse"},
        {"instructions": "be terse"},
        {"tools": [{"type": "function", "function": {"name": "lookup"}}]},
        {"tool_choice": "required"},
        {"parallel_tool_calls": False},
        {"functions": [{"name": "lookup"}]},
        {"function_call": {"name": "lookup"}},
        {"response_format": {"type": "json_object"}},
        {"modalities": ["text", "audio"]},
        {"audio": {"voice": "alloy"}},
        {"tool_config": {"function_calling_config": {"mode": "ANY"}}},
        {"safety_settings": [{"category": "x", "threshold": "y"}]},
    ],
)
def test_make_cache_key_includes_response_shaping_options(option: dict) -> None:
    messages = [{"role": "user", "content": "hi"}]
    assert make_cache_key(
        messages=messages,
        model="test",
        response_model=None,
        request_kwargs={},
    ) != make_cache_key(
        messages=messages,
        model="test",
        response_model=None,
        request_kwargs=option,
    )
