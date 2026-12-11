import pytest

from tests._models import User


@pytest.mark.parametrize("form", ["plain", "raw", "chat_cache", "native_cache"])
def test_user_extraction_from_system_blocks(claude, form):
    from anthropic.types.message import Message

    story = "Mike is 37 years old. "
    user = {"role": "user", "content": "Extract a user from the story."}
    if form in ("plain", "raw"):
        system = {"role": "system", "content": [{"type": "text", "text": story}]}
        result = claude.create(response_model=User if form == "plain" else None, messages=[system, user])
        if form == "raw":
            assert isinstance(result, Message)
            return
    else:
        blocks = [
            {"type": "text", "text": ("<story>" + story + "</story>\n") * 400, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "Extract the user from the story."},
        ]
        request = (
            {"messages": [{"role": "system", "content": blocks}, user]}
            if form == "chat_cache"
            else {"system": blocks, "messages": [user]}
        )
        result, raw = claude.create_with_completion(response_model=User, **request)
        assert raw.usage.cache_creation_input_tokens or raw.usage.cache_read_input_tokens
    assert isinstance(result, User)
    assert (result.name, result.age) == ("Mike", 37)
