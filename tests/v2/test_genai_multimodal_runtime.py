from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from google.genai import types

from instructor.v2.core.multimodal import PDF, Image, PDFWithGenaiFile
from instructor.v2.providers.genai import multimodal


@pytest.mark.parametrize(("cls", "mime"), [(Image, "image/png"), (PDF, "application/pdf")])
def test_media_source_precedence(monkeypatch, cls, mime):
    fetch = Mock(return_value=SimpleNamespace(content=b"remote"))
    monkeypatch.setattr(multimodal, "fetch_remote_content", fetch)
    for source, data in [(f"data:{mime};base64,QQ==", None), ("gs://file", "QQ==")]:
        part = cls(source=source, media_type=mime, data=data).to_genai()
        assert (part.inline_data.data, part.inline_data.mime_type) == (b"A", mime)
    with pytest.raises(ValueError, match="Image data is missing|Unsupported PDF format"):
        cls(source="local", media_type=mime).to_genai()
    fetch.assert_not_called()

    url = "https://example.com/file"
    part = cls(source=url, media_type=mime).to_genai()
    assert (part.inline_data.data, part.inline_data.mime_type) == (b"remote", mime)
    fetch.assert_called_once_with(url, max_bytes=cls._format.limit, timeout=30)
    part = cls(source=url, media_type=mime, data="QQ==").to_genai()
    assert part.inline_data.data == (b"remote" if cls is Image else b"A")


def test_only_google_file_uris_bypass_pdf_decoding(monkeypatch):
    uri = "https://generativelanguage.googleapis.com/v1beta/files/123"
    part = PDFWithGenaiFile(source=uri).to_genai()
    assert isinstance(part, types.Part) and part.file_data
    assert (part.file_data.file_uri, part.file_data.mime_type) == (uri, "application/pdf")
    encode = Mock()
    monkeypatch.setattr(multimodal, "pdf_to_genai", encode)
    for source in ("file.pdf", "https://other.invalid/?url=" + uri):
        pdf = PDFWithGenaiFile(source=source)
        assert pdf.to_genai() is encode.return_value
        encode.assert_called_with(pdf)


@pytest.mark.parametrize("uploaded", [False, True])
@pytest.mark.parametrize("active", [False, True])
def test_existing_file_must_be_uploaded_and_active(monkeypatch, uploaded, active):
    client = Mock()
    monkeypatch.setattr("google.genai.Client", lambda: client)
    files = client.files
    files.get.return_value = SimpleNamespace(
        source="UPLOADED" if uploaded else "OTHER",
        state="ACTIVE" if active else "PENDING",
        uri="gs://pdf",
        mime_type="application/pdf",
    )
    if uploaded and active:
        assert PDFWithGenaiFile.from_existing_genai_file("files/1") == PDFWithGenaiFile(source="gs://pdf")
    else:
        with pytest.raises(ValueError, match="uploaded PDFs"):
            PDFWithGenaiFile.from_existing_genai_file("files/1")
    files.get.assert_called_once_with(name="files/1")
    client.close.assert_called_once_with()


def test_media_extraction_preserves_other_parts():
    text = types.Part(text="leave me")
    inline = types.Part(text="data:image/png;base64,QQ==")
    content = types.UserContent(parts=[inline, text])
    (converted,) = multimodal.extract_multimodal_content([content])
    image, other = converted.parts
    assert isinstance(converted, types.UserContent) and converted.parts is not content.parts
    assert image.inline_data.data == b"A" and other is text
    assert content.parts and content.parts[0] is inline
    with pytest.raises(ValueError, match="Unsupported content type"):
        multimodal.extract_multimodal_content([object()])
    with pytest.raises(ValueError, match="Content parts are empty"):
        multimodal.extract_multimodal_content([types.Content(role="user", parts=[])])
