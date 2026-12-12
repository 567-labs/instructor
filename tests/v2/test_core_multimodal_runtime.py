from __future__ import annotations

import base64
from copy import deepcopy
from typing import Any
from unittest.mock import Mock

import pytest
from hypothesis import example, given, strategies as st

from instructor import Mode
from instructor.v2.core import multimodal as multimodal_module
from instructor.v2.core.multimodal import PDF, Audio, Image, autodetect_media, convert_contents, convert_messages


def test_unknown_types_are_rejected_before_encoding(monkeypatch):
    with pytest.raises(ValueError, match="Unsupported content type"):
        convert_contents([object()], Mode.TOOLS)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="Unsupported message type"):
        convert_messages([{"type": "video", "role": "user", "content": "x"}], Mode.TOOLS)
    invalid: Any = {"not": "a string or path"}
    with pytest.raises(ValueError, match="Unsupported image source type: dict"):
        Image.autodetect(invalid)
    monkeypatch.setattr(multimodal_module, "_encode", Mock(side_effect=AssertionError("encoded an invalid file")))
    for cls, reason in ((PDF, "Unsupported PDF"), (Audio, "Unsupported audio"), (Image, "unsupported base64 image")):
        with pytest.raises(ValueError, match=reason):
            cls.autodetect(b"not an image")


@given(tool=st.booleans(), null=st.booleans(), call_id=st.text(min_size=1))
def test_tool_turns_survive_content_conversion(tool: bool, null: bool, call_id: str) -> None:
    """1418a8c0, ea5a0e37, 4d138e2d. Metadata and omitted keys carry protocol state."""
    function = {"name": "lookup", "arguments": "{}"}
    call: dict[str, Any] = {"role": "assistant", "vendor": {"id": call_id}}
    if tool:
        call["tool_calls"] = [{"type": "function", "id": call_id, "function": function}]
    else:
        call["function_call"] = function
    if null:
        call["content"] = None
    result = {"role": "tool", "tool_call_id": call_id, "content": "ok"}
    turns = [call, result]
    original = deepcopy(turns)
    assert convert_messages(turns, Mode.TOOLS) == turns == original


def test_plain_null_content_becomes_empty_blocks() -> None:
    for role in ("assistant", "user"):
        assert convert_messages([{"role": role, "content": None}], Mode.TOOLS) == [{"role": role, "content": []}]


@given(st.binary(max_size=128), st.integers(0, 8192))
@example(b"", 0)
@example(b"invoice", 8192)
def test_bare_pdf_round_trips_through_native_formats(body: bytes, padding: int) -> None:
    """ac1ef380 and 4de8829b. Large encoded documents can exceed path limits."""
    body = b"%PDF-1.7" + body + b" " * padding
    encoded = base64.b64encode(body).decode("ascii")
    doc = PDF.autodetect(encoded)
    assert doc == autodetect_media(encoded) == PDF.from_raw_base64(encoded)
    assert doc.to_bedrock()["document"] == {"format": "pdf", "name": "document", "source": {"bytes": body}}
    assert doc.data == doc.source == encoded
    messages: list[dict[str, Any]] = [{"role": "user", "content": [encoded]}]
    native = convert_messages(messages, Mode.ANTHROPIC_TOOLS, autodetect_images=True)
    assert native[0]["content"] == [
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": encoded}}
    ]
    assert messages[0]["content"] == [encoded]


@pytest.mark.parametrize("media_type", [Image, Audio, PDF])
def test_remote_autodetection_preserves_transport_errors(monkeypatch, media_type):
    failure = OSError("remote media connection failed")

    monkeypatch.setattr(media_type, "autodetect", Mock(side_effect=failure))
    with pytest.raises(OSError) as exc:
        media_type.autodetect_safely("https://example.com/media")
    assert exc.value is failure
