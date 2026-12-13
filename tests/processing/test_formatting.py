"""Templates may edit text only. Signed history and attachments are opaque."""

from copy import deepcopy

import pytest
from hypothesis import given, strategies as st
from jinja2.exceptions import SecurityError
from pydantic import BaseModel, SecretStr

from instructor import Mode
from instructor.templating import handle_templating


def turns(text):
    return [
        {
            "messages": [
                {"role": "user", "content": text},
                {"role": "assistant", "content": [{"type": "text", "text": text}]},
            ]
        },
        {"message": text, "chat_history": [{"message": text}]},
        {"contents": [{"role": "user", "parts": [text, text]}]},
    ]


@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.COHERE_TOOLS])
@given(name=st.text(alphabet="雪😀ĕ abc0123{}", max_size=18))
def test_rendering_never_reinterprets_values_or_changes_messages(mode, name):
    """9368ad9f. Render each current turn and its history with the same context."""
    for request, rendered in zip(turns("Hello {{ name }}!"), turns(f"Hello {name}!"), strict=True):
        before = deepcopy(request)
        assert handle_templating(request, mode) == before
        assert handle_templating(request, mode, {"name": name}) == rendered
        assert request == before


def test_sandbox_blocks_private_attributes_but_allows_explicit_secret_access():
    class User(BaseModel):
        address: SecretStr

    user = User(address=SecretStr("Hidden City"))
    with pytest.raises(SecurityError):
        handle_templating(turns("{{ self.__init__.__globals__.__builtins__ }}")[0], Mode.TOOLS, {"user": user})
    message = turns("{{ user.address.get_secret_value() }}")[0]
    assert handle_templating(message, Mode.TOOLS, {"user": user}) == turns("Hidden City")[0]
    assert str(user.address) == "**********"


@pytest.mark.parametrize("thought", [True, False, None])
@given(
    signature=st.binary(max_size=24),
    text=st.sampled_from(["", "reply", "{{ missing }}", "https://example.test/img.png"]),
)
def test_genai_preserves_signed_parts_and_attachments(thought, signature, text):
    """#2253. Image parts have no text. Signed model text must survive verbatim."""
    from google.genai import types

    from instructor.v2.providers.genai import multimodal

    signed = types.Part(text=text, thought=thought, thought_signature=signature)
    image = types.Part.from_uri(file_uri="gs://example/cat.png", mime_type="image/png")
    original = [
        types.ModelContent(parts=[signed]),
        types.Content(role="user", parts=[types.Part(text="Describe {{ subject }}"), image]),
    ]
    before = deepcopy(original)
    with pytest.MonkeyPatch.context() as patch:

        def reject_fetch(source):
            assert source == "Describe {{ subject }}"
            return source

        patch.setattr(multimodal, "autodetect_media", reject_fetch)
        contents = multimodal.extract_multimodal_content(original)
    history, user = handle_templating({"contents": contents}, Mode.GENAI_TOOLS, {"subject": "this image"})["contents"]
    assert isinstance(history, types.ModelContent)
    assert history == before[0] and user.parts[1] == image
    assert user.parts[0].text == "Describe this image"
    assert original == before
