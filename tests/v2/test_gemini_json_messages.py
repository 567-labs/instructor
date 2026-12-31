from __future__ import annotations

from pydantic import BaseModel

from instructor.v2.providers.gemini.utils import handle_gemini_json


class User(BaseModel):
    name: str


def test_handle_gemini_json_accepts_empty_messages() -> None:
    response_model, kwargs = handle_gemini_json(User, {"messages": []})

    assert response_model is User
    assert "contents" in kwargs
    assert kwargs["contents"][0]["role"] == "user"


def test_handle_gemini_json_appends_schema_to_string_system_message() -> None:
    messages = [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "Extract: Jason"},
    ]

    _, kwargs = handle_gemini_json(User, {"messages": messages})

    system_prompt = kwargs["contents"][0]["parts"][0]
    assert system_prompt.startswith("*Be terse.\n\n")
    assert "json_schema" in system_prompt
    assert messages[0]["content"] == "Be terse."


def test_handle_gemini_json_appends_schema_to_list_system_message() -> None:
    """List content must not be extended character by character with the schema."""
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "Be terse."}]},
        {"role": "user", "content": "Extract: Jason"},
    ]

    _, kwargs = handle_gemini_json(User, {"messages": messages})

    contents = kwargs["contents"]
    assert [content["role"] for content in contents] == ["user"]
    system_prompt, user_prompt = contents[0]["parts"]
    assert system_prompt.startswith("*Be terse.\n\n")
    assert "json_schema" in system_prompt
    assert user_prompt == "Extract: Jason"
    assert messages[0]["content"] == [{"type": "text", "text": "Be terse."}]
