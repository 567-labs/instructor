import pytest
import vertexai.generative_models as gm
from instructor.v2.providers.vertexai.handlers import (
    vertexai_message_parser,
    vertexai_message_list_parser,
)


def test_vertexai_message_parser_string_content():
    message = {"role": "user", "content": "Hello, world!"}
    result = vertexai_message_parser(message)

    assert isinstance(result, gm.Content)
    assert result.role == "user"
    assert len(result.parts) == 1
    assert isinstance(result.parts[0], gm.Part)
    assert result.parts[0].text == "Hello, world!"


def test_vertexai_message_parser_list_content():
    message = {
        "role": "user",
        "content": [
            "Hello, ",
            gm.Part.from_text("world!"),
            gm.Part.from_text(" How are you?"),
        ],
    }
    result = vertexai_message_parser(message)

    assert isinstance(result, gm.Content)
    assert result.role == "user"
    assert len(result.parts) == 3
    assert isinstance(result.parts[0], gm.Part)
    assert isinstance(result.parts[1], gm.Part)
    assert isinstance(result.parts[2], gm.Part)
    assert result.parts[0].text == "Hello, "
    assert result.parts[1].text == "world!"
    assert result.parts[2].text == " How are you?"


def test_vertexai_message_parser_invalid_content():
    message = {"role": "user", "content": 123}  # Invalid content type

    with pytest.raises(ValueError, match="Unsupported message content type"):
        vertexai_message_parser(message)


def test_vertexai_message_parser_invalid_list_item():
    message = {"role": "user", "content": ["Hello", 123, gm.Part.from_text("world!")]}

    with pytest.raises(ValueError, match="Unsupported content type in list"):
        vertexai_message_parser(message)


class TestVertexAISystemMessageHandling:
    """Tests that system messages are properly extracted and prepended to user messages.

    VertexAI only accepts 'user' and 'model' as valid content roles. Passing
    role='system' causes an API error. The message list parser should extract
    system messages and prepend them to the first user message.
    """

    def test_system_message_prepended_to_first_user_message(self):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"},
        ]
        result = vertexai_message_list_parser(messages)

        assert len(result) == 1
        assert result[0].role == "user"
        assert "You are a helpful assistant." in result[0].parts[0].text
        assert "Hello!" in result[0].parts[0].text

    def test_system_message_not_passed_as_content_role(self):
        """System messages must never produce Content with role='system'."""
        messages = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Summarize this."},
        ]
        result = vertexai_message_list_parser(messages)

        for content in result:
            assert content.role in ("user", "model"), (
                f"VertexAI received invalid role '{content.role}'; "
                f"only 'user' and 'model' are accepted"
            )

    def test_multiple_system_messages_merged(self):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "system", "content": "Always respond in JSON."},
            {"role": "user", "content": "Hello!"},
        ]
        result = vertexai_message_list_parser(messages)

        assert len(result) == 1
        text = result[0].parts[0].text
        assert "You are a helpful assistant." in text
        assert "Always respond in JSON." in text
        assert "Hello!" in text

    def test_system_message_with_list_content(self):
        messages = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "You are a coding assistant."},
                ],
            },
            {"role": "user", "content": "Write Python code."},
        ]
        result = vertexai_message_list_parser(messages)

        assert len(result) == 1
        text = result[0].parts[0].text
        assert "You are a coding assistant." in text
        assert "Write Python code." in text

    def test_no_system_messages_unchanged(self):
        messages = [
            {"role": "user", "content": "Hello!"},
            {"role": "model", "content": "Hi there!"},
        ]
        result = vertexai_message_list_parser(messages)

        assert len(result) == 2
        assert result[0].role == "user"
        assert result[0].parts[0].text == "Hello!"
        assert result[1].role == "model"
        assert result[1].parts[0].text == "Hi there!"

    def test_system_message_only_creates_user_message(self):
        """When there are only system messages and no user messages,
        a user message should be created from the system content."""
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
        ]
        result = vertexai_message_list_parser(messages)

        assert len(result) == 1
        assert result[0].role == "user"
        assert "You are a helpful assistant." in result[0].parts[0].text

    def test_system_message_with_conversation_history(self):
        """System messages should be prepended to the first user message
        even when there's a multi-turn conversation."""
        messages = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "model", "content": "4"},
            {"role": "user", "content": "And 3+3?"},
        ]
        result = vertexai_message_list_parser(messages)

        assert len(result) == 3
        # System content prepended to first user message
        assert "Be brief." in result[0].parts[0].text
        assert "What is 2+2?" in result[0].parts[0].text
        # Subsequent messages unmodified
        assert result[1].role == "model"
        assert result[1].parts[0].text == "4"
        assert result[2].role == "user"
        assert result[2].parts[0].text == "And 3+3?"
