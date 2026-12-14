from __future__ import annotations

import base64
import io
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, strategies as st

from instructor import Mode
from instructor.v2.core.multimodal import Audio, autodetect_media, convert_messages


@pytest.fixture
def wav_bytes() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(b"\x00\x00" * 80)
    return buffer.getvalue()


@pytest.mark.parametrize("media_type", ["audio/wav", "audio/x-wav", "AUDIO/X-WAV;charset=utf-8"])
def test_wav_data_uri_matches_file_audio(media_type: str, wav_bytes: bytes, tmp_path: Path) -> None:
    path = tmp_path / "clip.wav"
    path.write_bytes(wav_bytes)
    encoded = base64.b64encode(wav_bytes).decode()
    source = f"data:{media_type};base64,{encoded}"

    from_file = Audio.from_path(path)
    from_data = Audio.from_base64(source)
    assert from_data.media_type == from_file.media_type == "audio/wav"
    assert from_data.data == from_file.data == encoded
    assert from_data.source == source
    assert Audio.autodetect(source) == from_data
    assert autodetect_media(source) == from_data
    wire = {"type": "input_audio", "input_audio": {"data": encoded, "format": "wav"}}
    assert from_data.to_openai(Mode.TOOLS) == from_file.to_openai(Mode.TOOLS) == wire
    assert convert_messages([{"role": "user", "content": [source]}], Mode.TOOLS, True)[0]["content"] == [wire]


def test_wav_alias_preserves_bytes_in_genai_content(wav_bytes: bytes) -> None:
    pytest.importorskip("google.genai")
    encoded = base64.b64encode(wav_bytes).decode()
    audio = Audio.from_base64(f"data:audio/x-wav;base64,{encoded}")

    part = audio.to_genai()

    assert part.inline_data is not None
    assert part.inline_data.mime_type == "audio/wav"
    assert part.inline_data.data == wav_bytes


def test_unsupported_audio_data_uri_still_raises(wav_bytes: bytes) -> None:
    encoded = base64.b64encode(wav_bytes).decode()
    with pytest.raises(ValueError, match="Unsupported audio format"):
        Audio.from_base64(f"data:video/mp4;base64,{encoded}")


def test_audio_path_with_unknown_media_type(tmp_path: Path, wav_bytes: bytes) -> None:
    path = tmp_path / "clip.instructor-no-mime"
    path.write_bytes(wav_bytes)
    with pytest.raises(ValueError, match="Unsupported audio format"):
        Audio.from_path(path)


@pytest.mark.parametrize(
    "suffix,alias",
    [("flac", "x-flac"), ("aac", "x-aac"), ("aac", "vnd.dlna.adts"), ("m4a", "x-m4a"), ("m4a", "mp4a-latm")],
)
@given(data=st.binary(min_size=1, max_size=128))
def test_native_and_inline_audio_aliases(suffix, alias, data):
    """ef5c8fe9, f8e98261. Windows MIME names and missing registry entries preserve the original bytes."""
    encoded = base64.b64encode(data).decode()
    uri = f"data:audio/{alias};base64,{encoded}"
    audio = Audio.from_base64(uri)
    assert Audio.is_base64(uri) and audio == Audio.autodetect(uri) == autodetect_media(uri)
    assert audio.media_type == "audio/" + suffix and audio.source == uri
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        path = Path(root) / f"clip.{suffix}"
        path.write_bytes(data)
        native = Audio.from_path(path)
        assert native.data == audio.data == encoded
        assert native.media_type == audio.media_type or (suffix == "m4a" and native.media_type == "audio/mp4")
        for mime in (f"audio/{alias}", None):
            patch.setattr("mimetypes.guess_type", lambda _, mime=mime: (mime, None))
            fallback = Audio.from_path(path)
            assert (fallback.media_type, fallback.data) == (audio.media_type, encoded)
    with pytest.raises(ValueError, match="Expected WAV or MP3"):
        audio.to_openai(Mode.TOOLS)


@pytest.mark.parametrize("mime,fmt", [("audio/x-wav", "wav"), ("audio/mpeg", "mp3")])
def test_chat_uses_the_normalized_audio_format(tmp_path, monkeypatch, mime, fmt):
    path = tmp_path / f"clip.{fmt}"
    path.write_bytes(b"fake")
    monkeypatch.setattr("mimetypes.guess_type", lambda _: (mime, None))
    audio = Audio.from_path(path)
    assert audio.media_type == ("audio/wav" if fmt == "wav" else mime)
    assert audio.to_openai(Mode.TOOLS)["input_audio"] == {"data": "ZmFrZQ==", "format": fmt}
