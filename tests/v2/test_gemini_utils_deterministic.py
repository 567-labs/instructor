from __future__ import annotations

import pytest

from instructor.v2.core.multimodal import Image
from instructor.v2.providers.gemini import utils


def test_genai_keeps_native_turns_and_files_by_identity():
    types = pytest.importorskip("google.genai.types")
    existing = types.UserContent(parts=[types.Part(text="existing")])
    uploaded = types.File(name="files/local")
    image = Image(source="gs://bucket/file", media_type="image/png", data="QQ==")
    first, turn, file, mixed = utils.convert_to_genai_messages(
        ["hello", existing, uploaded, {"role": "user", "content": ["one", image]}]
    )
    assert first == types.Content(role="user", parts=[types.Part(text="hello")])
    assert turn is existing and file is uploaded
    data = types.Part.from_bytes(data=b"A", mime_type="image/png")
    assert mixed == types.Content(role="user", parts=[types.Part(text="one"), data])
