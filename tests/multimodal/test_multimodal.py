"""Exercise legacy media imports, source detection, download policy and wire formats."""

import base64
import errno
from pathlib import Path
from typing import Any
from unittest.mock import Mock, call, patch

import pytest
import requests
from hypothesis import example, given, strategies as st

from instructor import Mode
from instructor.processing.multimodal import PDF, Audio, Image, autodetect_media, convert_contents, convert_messages
from instructor.v2.core import multimodal as media
from instructor.v2.core.errors import MultimodalError
from instructor.v2.core.remote import RemoteContent

URL = "hTTpS://example.invalid/resource"
PNG_DATA = "iVBORw0KGgo="
PNG = f"data:image/png;base64,{PNG_DATA}"
IMAGE_BLOCKS = {
    Mode.TOOLS: {"type": "image_url", "image_url": {"url": PNG}},
    Mode.ANTHROPIC_TOOLS: {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG_DATA}},
    Mode.RESPONSES_TOOLS: {"type": "input_image", "image_url": PNG},
}
SAMPLES = [
    (Image, "jpg", "image/jpeg", b"\xff\xd8\xff"),
    (Image, "png", "image/png", b"\x89PNG\r\n\x1a\n"),
    (Image, "webp", "image/webp", b"RIFFabcdWEBP"),
    (Image, "gif", "image/gif", b"GIF87a"),
    (Image, "gif", "image/gif", b"GIF89a"),
    (PDF, "pdf", "application/pdf", b"%PDF-1.7"),
    (Audio, "wav", "audio/wav", b"RIFF"),
    (Audio, "mp3", "audio/mpeg", b"ID3"),
]
samples = pytest.mark.parametrize(("cls", "suffix", "mime", "body"), SAMPLES)
formats = pytest.mark.parametrize("cls", [Image, Audio, PDF])


def encoded(body: bytes) -> str:
    return base64.b64encode(body).decode("ascii")


@pytest.fixture
def http(monkeypatch):
    get, head = Mock(), Mock()
    monkeypatch.setattr(media, "fetch_remote_content", get)
    monkeypatch.setattr(media, "probe_remote_content_type", head)
    return get, head


@samples
def test_inline_and_local_sources(cls, suffix, mime, body, tmp_path):
    path = tmp_path / f"item.{suffix}"
    path.write_bytes(body)
    local = cls.from_path(path)
    data = encoded(body)
    uri = f"data:{mime};base64,{data}"
    inline = cls.from_url(uri)
    assert cls.autodetect(str(path)) == cls.autodetect(path) == autodetect_media(path) == local
    assert local.source == (str(path) if cls is Audio else path)
    if cls is PDF:
        assert local.to_openai(Mode.RESPONSES_TOOLS)["filename"] == path.name
    assert cls.autodetect(uri) == autodetect_media(uri) == inline
    assert (inline.source, inline.data, local.data) == (uri, data, data)
    assert inline.media_type == local.media_type == mime
    assert autodetect_media(inline) is inline
    if cls is not Audio:
        assert cls.autodetect(data) == cls.from_raw_base64(data) == cls(source=data, data=data, media_type=mime)


@formats
def test_file_errors_distinguish_missing_empty_and_unsupported(cls, tmp_path):
    path = tmp_path / "item.txt"
    assert cls.autodetect_safely(path) == cls.autodetect_safely(str(path)) == str(path)
    with pytest.raises(FileNotFoundError, match=f"{cls.__name__} file not found"):
        cls.from_path(path)
    path.touch()
    with pytest.raises(ValueError, match=f"{cls.__name__} file is empty"):
        cls.autodetect(path)
    path.write_text("text")
    with pytest.raises(ValueError, match="format: text/plain"):
        cls.from_path(path)


@samples
@pytest.mark.parametrize("named", [False, True], ids=["probe", "extension"])
def test_http_selection_and_timeouts(cls, suffix, mime, body, named, http):
    get, head = http
    url = f"{URL}.{suffix}?download=1" if named else URL
    head.return_value = media._normalize_media_type(f"{mime.upper()}; charset=utf-8")
    get.return_value = RemoteContent(body, head.return_value, URL)
    item = cls.from_url(url)
    assert autodetect_media(url) == item
    assert (item.source, item.media_type) == (url, mime)
    if cls is PDF:
        assert convert_contents(item, Mode.MISTRAL_TOOLS) == [{"type": "document_url", "document_url": url}]
    # from_url and autodetect both keep known image/document URLs. Only audio needs bytes.
    probes, downloads, data = (1, 2, encoded(body)) if cls is Audio else (2, 0, None)
    assert head.call_args_list == ([] if named else [call(url, timeout=30)] * probes)
    assert get.call_args_list == [call(url, timeout=30, max_bytes=media.MAX_AUDIO_BYTES)] * downloads
    assert item.data == data


@samples
@given(timeout=st.integers(1, 600), tail=st.binary(max_size=40))
def test_public_gcs_download(cls, suffix, mime, body, timeout, tail):
    """d3f80463. Forward GCS timeouts and preserve binary content and the original URI."""
    body += tail
    get, head = Mock(), Mock()
    path = f"bucket/a/b.{suffix}"
    uri, url = f"gs://{path}", f"https://storage.googleapis.com/{path}"
    get.return_value = RemoteContent(body, mime, url)
    with patch.multiple(media, fetch_remote_content=get, probe_remote_content_type=head):
        item = cls.from_gs_url(uri, timeout=timeout)
        assert (item.source, item.data, item.media_type) == (uri, encoded(body), mime)
        assert cls.from_url(uri) == cls.autodetect(uri) == item
    limits = {Image: media.MAX_IMAGE_BYTES, PDF: media.MAX_PDF_BYTES, Audio: media.MAX_AUDIO_BYTES}
    assert get.call_args_list == [call(url, timeout=t, max_bytes=limits[cls]) for t in (timeout, 30, 30)]
    head.assert_not_called()


@formats
def test_gcs_requires_public_supported_content(cls, http):
    get, _ = http
    with pytest.raises(ValueError, match="must start with gs://"):
        cls.from_gs_url(URL)
    get.assert_not_called()
    get.return_value = RemoteContent(b"bad", "text/plain", URL)
    with pytest.raises(ValueError, match="format: text/plain"):
        cls.from_gs_url("gs://bucket/readme")
    get.side_effect = requests.HTTPError("private")
    with pytest.raises(ValueError, match="Failed to access GCS") as caught:
        cls.from_gs_url("gs://bucket/missing")
    assert caught.value.__cause__ is get.side_effect


@pytest.mark.parametrize("cls", [Image, PDF])
def test_unsupported_url_or_failed_probe_never_downloads(cls, http):
    get, head = http
    with pytest.raises(ValueError, match="format: text/plain"):
        cls.from_url(URL + ".txt")
    head.return_value = "text/html"
    assert autodetect_media(URL) == URL
    head.assert_called_once_with(URL, timeout=30)
    head.side_effect = requests.HTTPError()
    with pytest.raises(ValueError, match="Failed to fetch") as caught:
        cls.from_url(URL)
    assert caught.value.__cause__ is head.side_effect
    get.assert_not_called()


def test_remote_image_is_downloaded_only_for_anthropic_and_never_cached_globally(http):
    url = "hTTp://example.invalid/image.jpg"
    get, _ = http
    for body in (b"first", b"second"):
        get.return_value = RemoteContent(body, "image/jpeg", url)
        image = Image.autodetect(url)
        assert image.to_openai(Mode.TOOLS) == {"type": "image_url", "image_url": {"url": url}}
        assert image.to_anthropic() == {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": encoded(body)},
        }
    assert get.call_args_list == [call(url, timeout=30, max_bytes=media.MAX_IMAGE_BYTES)] * 2


@pytest.mark.parametrize("mode", IMAGE_BLOCKS)
def test_text_image_and_native_blocks_preserve_message_metadata(mode):
    image = Image.from_url(PNG)
    native = {"type": "custom", "value": 9}
    text = {"type": "input_text" if mode is Mode.RESPONSES_TOOLS else "text", "text": "extract"}
    block = IMAGE_BLOCKS[mode]
    assert convert_contents("plain", mode) == "plain"
    assert convert_contents(native, mode) == [native]
    turns: list[dict[str, Any]] = [
        {"role": "assistant", "content": "hello"},
        {"role": "user", "name": "a", "content": ["extract", native, image]},
        {"role": "user", "content": image},
    ]
    assert convert_messages(turns, mode) == [
        turns[0],
        {**turns[1], "content": [text, native, block]},
        {**turns[2], "content": [block]},
    ]


def test_mixed_autodetection_and_typed_passthrough():
    typed = {"type": "audio", "role": "user", "content": "unchanged"}
    params = {"type": "image", "source": PNG, "cache_control": {"type": "ephemeral"}}
    parts = [PNG, params, Image.from_url(PNG), "data:audio/wav;base64,UklGRg=="]
    user = {"role": "user", "name": "a", "content": params}
    turns = [typed, dict(user, content=parts), user]
    kept, mixed, single = convert_messages(turns, Mode.TOOLS, autodetect_images=True)
    block = IMAGE_BLOCKS[Mode.TOOLS]
    audio = {"type": "input_audio", "input_audio": {"format": "wav", "data": "UklGRg=="}}
    assert kept is typed and single == dict(user, content=[block])
    assert mixed == dict(user, content=[block, block, block, audio])
    cached = {**IMAGE_BLOCKS[Mode.ANTHROPIC_TOOLS], "cache_control": {"type": "ephemeral"}}
    assert convert_messages([user], Mode.ANTHROPIC_TOOLS, autodetect_images=True) == [dict(user, content=[cached])]
    with pytest.raises(NotImplementedError):
        convert_messages(turns, Mode.GEMINI_TOOLS)


def test_unsupported_and_corrupted_content(http):
    assert media.requests is requests
    assert media._normalize_media_type(None) is None
    for cls in (Image, PDF):
        with pytest.raises(ValueError, match="Invalid or unsupported base64"):
            cls.from_raw_base64(encoded(b"RIFFabcdWAVE"))
    with pytest.raises(ValueError, match="Unable to determine audio source"):
        Audio.autodetect("bad")
    with pytest.raises(ValueError, match="Unsupported audio format"):
        Audio.from_base64("data:audio/ogg;base64,YQ==")
    get, _ = http
    get.return_value = RemoteContent(b"video", "video/mp4", URL)
    with pytest.raises(ValueError, match="Unsupported audio format"):
        Audio.from_url(URL + ".mp4")


def test_only_opaque_sources_try_each_format(monkeypatch, tmp_path):
    audio = Audio(source="sample", media_type="audio/wav")
    probe = Mock(return_value=audio)
    monkeypatch.setattr(Audio, "autodetect_safely", probe)
    missing = str(tmp_path / "missing.png")
    assert autodetect_media(missing) == missing
    probe.assert_not_called()
    assert autodetect_media("opaque-source") is autodetect_media("text.unknown-extension") is audio


@pytest.mark.parametrize("source", [URL + "?key=secret", URL + "#token", "HTTPS://user:secret@host/a.pdf", "a" * 256])
def test_large_or_signed_pdf_names_are_bounded(source):
    pdf = PDF(source=source, data="YQ==")
    assert pdf.to_openai(Mode.RESPONSES_TOOLS)["filename"] == "document.pdf"
    assert pdf.to_openai(Mode.TOOLS)["file"]["filename"] == "document.pdf"
    assert pdf.source == source


@pytest.mark.parametrize(("cls", "mime"), [(Image, "image/png"), (PDF, "application/pdf"), (Audio, "audio/x-wav")])
@given(
    raw=st.binary(min_size=1, max_size=256),
    params=st.sampled_from(["", ";charset=utf-8", ";name=photo.jpg", ";charset=utf-8;name=report.pdf"]),
    upper=st.booleans(),
)
def test_data_uri_payload_survives_normalization(cls, mime: str, raw: bytes, params: str, upper: bool) -> None:
    """021c32d9, 8bbdc44a, 8ab9232e and 3a315b82."""
    data = encoded(raw)
    prefix = f"data:{mime}{params};base64,"
    uri = (prefix.upper() if upper else prefix) + data
    assert cls.is_base64(uri)
    item = autodetect_media(uri)
    assert item == cls(source=uri, data=data, media_type="audio/wav" if cls is Audio else mime)
    request = [{"role": "user", "content": [uri]}]
    block = convert_messages(request, Mode.TOOLS, autodetect_images=True)[0]["content"][0]
    canonical = f"data:{mime};base64,{data}"
    assert request[0]["content"] == [uri]
    if cls is Audio:
        assert block == {"type": "input_audio", "input_audio": {"format": "wav", "data": data}}
        return
    inline = cls(source=uri, media_type=mime)
    assert inline.to_anthropic()["source"]["data"] == data
    if cls is Image:
        assert block == {"type": "image_url", "image_url": {"url": canonical}}
        return
    assert inline.to_openai(Mode.RESPONSES_TOOLS)["file_data"] == canonical
    filename = uri if len(uri) <= 255 else "document.pdf"
    assert block == {"type": "file", "file": {"filename": filename, "file_data": canonical}}


def test_bad_or_mismatched_data_uris_are_rejected() -> None:
    assert not Image.is_base64("data:image/png;charset=utf-8,aW1hZ2U=")
    assert not PDF.is_base64("data:application/json;base64,e30=")
    with pytest.raises(MultimodalError, match="Unsupported image format: image/tiff"):
        Image.from_base64("data:image/TIFF;base64,aW1hZ2U=")
    with pytest.raises(ValueError, match="Unsupported PDF format: image/png"):
        PDF.from_base64("data:image/PNG;base64,JVBERi0=")


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (FileNotFoundError("gone"), "PDF file not found"),
        (OSError(errno.ENAMETOOLONG, "too long"), "PDF file name too long"),
        (OSError(5, "read error"), "Unable to read PDF file"),
    ],
)
def test_path_errors_report_pdf_metadata_and_allow_image_fallback(error, message, monkeypatch):
    monkeypatch.setattr(Path, "is_file", Mock(side_effect=error))
    with pytest.raises(MultimodalError, match=message) as caught:
        PDF.autodetect("report.pdf")
    assert (caught.value.content_type, caught.value.file_path) == ("pdf", "report.pdf")
    data = encoded(b"\xff\xd8\xffimage")
    assert Image.autodetect(data) == Image(source=data, data=data, media_type="image/jpeg")


@pytest.mark.parametrize(("cls", "mime", "magic"), [(c, m, b) for c, _, m, b in SAMPLES if c is not Audio])
@given(st.binary(max_size=128), st.integers(0, 4))
@example(bytes(100), 0)
@example(b"\xe0" + bytes(100), 4)
def test_suffixless_text_and_line_wrapped_base64_never_probe_local_files(cls, mime, magic, tail, split):
    """6ea26eb4. Every supported file signature survives whitespace inside its base64 prefix."""
    data = encoded(magic + tail)
    wrapped = data[:split] + "\r\n" + data[split:]
    with patch.object(Path, "is_file", side_effect=AssertionError("unexpected access to local filesystem")):
        if cls is Image:
            assert Image.autodetect(magic + tail) == Image(source=data, data=data, media_type=mime)
        assert autodetect_media(wrapped) == cls(source=wrapped, data=wrapped, media_type=mime)


@pytest.mark.parametrize(
    "text",
    ["Explain this chart.", "背景に何がありますか？", "Which image is this?", "JVBERi" + "!" * 4100],
    ids=["period", "unicode", "question", "bad-pdf"],
)
def test_plain_text_never_probes_local_files(text):
    with patch.object(Path, "is_file", side_effect=AssertionError("unexpected access to local filesystem")):
        assert autodetect_media(text) is text


@given(payload=st.binary(min_size=1, max_size=128), detect=st.booleans())
def test_anthropic_detects_bare_sources_but_preserves_explicit_blocks(payload, detect):
    from instructor import Provider
    from instructor.v2.core.registry import mode_registry

    handler = mode_registry.get_handlers(Provider.ANTHROPIC, Mode.TOOLS)
    data = encoded(payload)
    uri = "data:image/png;base64," + data
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}
    text = {"type": "text", "text": uri}
    parts = [uri, text, image, Image.from_base64(uri)]
    _, options = handler.prepare(
        None, {"messages": [{"role": "user", "content": parts}], "autodetect_images": detect}, False
    )
    assert options["messages"][0]["content"] == [image if detect else text, text, image, image]
    assert parts[0] is uri and isinstance(parts[-1], Image)
