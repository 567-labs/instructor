from __future__ import annotations

import base64
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from hypothesis import example, given, strategies as st

from instructor import Mode
from instructor.v2.core import multimodal as multimodal_module
from instructor.v2.core.multimodal import (
    PDF,
    Audio,
    Image,
    ImageWithCacheControl,
    autodetect_media,
    convert_contents,
    convert_messages,
)
from instructor.v2.core.remote import RemoteContent


def test_convert_contents_uses_responses_text_shape() -> None:
    assert convert_contents("hello", Mode.RESPONSES_TOOLS) == "hello"
    assert convert_contents(["hello"], Mode.RESPONSES_TOOLS) == [{"type": "input_text", "text": "hello"}]


def test_provider_urls_preserve_case_and_remain_lazy():
    pdf = PDF(source="hTTpS://example.com/doc.pdf")
    assert convert_contents(pdf, Mode.MISTRAL_TOOLS) == [{"type": "document_url", "document_url": pdf.source}]
    url = "hTTpS://example.com/photo.png"
    image = Image.autodetect(url)
    assert image == autodetect_media(url) and image.to_openai(Mode.TOOLS)["image_url"]["url"] == url


def test_unknown_types_are_rejected_before_encoding(monkeypatch):
    with pytest.raises(ValueError, match="Unsupported content type"):
        convert_contents([object()], Mode.TOOLS)  # ty: ignore[invalid-argument-type]
    invalid: Any = {"not": "a string or path"}
    with pytest.raises(ValueError, match="Unsupported image source type: dict"):
        Image.autodetect(invalid)
    encode = Mock(side_effect=AssertionError("encoded an invalid file"))
    monkeypatch.setattr(multimodal_module, "_encode", encode)
    for cls, reason in ((PDF, "Unsupported PDF"), (Audio, "Unsupported audio"), (Image, "unsupported base64 image")):
        with pytest.raises(ValueError, match=reason):
            cls.autodetect(b"not an image")
    encode.assert_not_called()


def test_webp_mime_type_is_registered() -> None:
    import mimetypes

    assert mimetypes.guess_type("image.webp")[0] == "image/webp"


def test_autodetect_media_uses_mime_type_shortcut(monkeypatch: pytest.MonkeyPatch) -> None:
    image = Image(source="file.png", media_type="image/png", data="AA==")
    monkeypatch.setattr("mimetypes.guess_type", lambda _: ("image/png", None))
    monkeypatch.setattr(Image, "autodetect_safely", lambda _source: image)

    monkeypatch.setattr(Audio, "autodetect_safely", Mock(side_effect=AssertionError("unexpected audio probe")))
    assert autodetect_media("picture.png") is image


def test_convert_messages_detects_image_params_before_encoding(monkeypatch):
    params = multimodal_module.ImageParams(
        type="image", source="data:image/png;base64,AA==", cache_control={"type": "ephemeral"}
    )
    image = ImageWithCacheControl.from_image_params(params)
    encode = Mock(return_value=[{"type": "text", "text": "converted"}])
    monkeypatch.setattr(multimodal_module, "autodetect_media", lambda source: f"detected:{source}")
    monkeypatch.setattr(multimodal_module, "convert_contents", encode)
    user = {"role": "user", "name": "tester", "content": ["photo.png", params]}
    assert convert_messages([user], Mode.TOOLS, autodetect_images=True) == [dict(user, content=encode.return_value)]
    encode.assert_called_once_with(["detected:photo.png", image], Mode.TOOLS)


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
    original = deepcopy([call, result])
    assert convert_messages([call, result], Mode.TOOLS) == original
    assert [call, result] == original


def test_plain_null_content_becomes_empty_blocks() -> None:
    for role in ("assistant", "user"):
        assert convert_messages([{"role": role, "content": None}], Mode.TOOLS) == [{"role": role, "content": []}]


def test_convert_messages_rejects_unknown_typed_message() -> None:
    with pytest.raises(ValueError, match="Unsupported message type"):
        convert_messages([{"type": "video", "role": "user", "content": "x"}], Mode.TOOLS)


@pytest.mark.parametrize("name", [None, "Invoice"])
def test_pdf_to_bedrock_with_raw_base64_source(name: str | None) -> None:
    body = (Path(__file__).parents[1] / "assets" / "invoice.pdf").read_bytes()
    encoded = base64.b64encode(body).decode("ascii")
    pdf = PDF.from_raw_base64(encoded)
    assert PDF.autodetect(encoded) == autodetect_media(encoded) == pdf
    original = pdf.model_dump()

    result = pdf.to_bedrock(name=name)

    assert result["document"] == {"format": "pdf", "name": name or "document", "source": {"bytes": body}}
    assert pdf.model_dump() == original

    for source in (encoded, "https://example.com/report.pdf"):
        with pytest.raises(ValueError, match="PDF data is missing"):
            PDF(source=source).to_bedrock()


def test_audio_from_url_raises_value_error_for_unsupported_content_type(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        multimodal_module,
        "fetch_remote_content",
        lambda url, **_kwargs: RemoteContent(content=b"\x00\x01\x02", content_type="video/mp4", url=url),
    )

    with pytest.raises(ValueError, match="Unsupported audio format"):
        Audio.from_url("https://example.com/clip.mp4")


@given(st.binary(max_size=128), st.integers(0, 8192))
@example(b"", 0)
@example(b"invoice", 8192)
def test_bare_pdf_round_trips_through_native_formats(body: bytes, padding: int) -> None:
    """ac1ef380 and 4de8829b. Large encoded documents can exceed path limits."""
    body = b"%PDF-1.7" + body + b" " * padding
    encoded = base64.b64encode(body).decode("ascii")
    doc = PDF.autodetect(encoded)
    assert doc.data == doc.source == encoded
    assert autodetect_media(encoded) == doc
    assert doc.to_bedrock()["document"]["source"]["bytes"] == body
    messages: list[dict[str, Any]] = [{"role": "user", "content": [encoded]}]
    native = convert_messages(messages, Mode.ANTHROPIC_TOOLS, autodetect_images=True)
    assert native[0]["content"] == [
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": encoded}}
    ]
    assert messages[0]["content"] == [encoded]


def test_pdf_prefix_with_invalid_tail_stays_text() -> None:
    text = "JVBERi" + "!" * 4100
    assert autodetect_media(text) == text


@pytest.mark.parametrize("media_type", [Image, Audio, PDF])
def test_remote_autodetection_preserves_transport_errors(monkeypatch, media_type):
    failure = OSError("remote media connection failed")

    monkeypatch.setattr(media_type, "autodetect", Mock(side_effect=failure))
    with pytest.raises(OSError) as exc:
        media_type.autodetect_safely("https://example.com/media")
    assert exc.value is failure
