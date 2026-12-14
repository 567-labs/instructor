"""Google GenAI-specific multimodal encoders."""

from __future__ import annotations

import base64
from collections.abc import Callable
from typing import Any, TypeVar

from instructor._optional import _managed, sdk_attribute
from instructor.v2.core.media_http import MAX_IMAGE_BYTES, MAX_PDF_BYTES, fetch_remote_content, inline_data, is_http_url
from instructor.v2.core.multimodal import PDF, Audio, Image, autodetect_media
from instructor.v2.providers.genai.templating import _unsigned_text


def _types() -> Any:
    hint = 'google-genai package is required. Install it with `uv pip install "instructor[google-genai]"`.'
    return sdk_attribute("google.genai:types", required=hint)


def image_to_genai(image: Image) -> Any:
    return _binary_part(image, MAX_IMAGE_BYTES, prefer_url=True)


def audio_to_genai(audio: Audio) -> Any:
    types = _types()
    if audio.data is None:
        raise TypeError("Audio data is missing for base64 decoding.")
    return types.Part.from_bytes(data=base64.b64decode(audio.data), mime_type=audio.media_type)


def pdf_to_genai(pdf: PDF) -> Any:
    return _binary_part(pdf, MAX_PDF_BYTES)


def _binary_part(media: Image | PDF, limit: int, *, prefer_url: bool = False) -> Any:
    types = _types()
    if is_http_url(media.source) and (prefer_url or not media.data):
        data = fetch_remote_content(media.source, max_bytes=limit, timeout=30).content
    else:
        encoded = inline_data(media) if prefer_url else inline_data(media, "Unsupported PDF format")
        data = base64.b64decode(encoded)
    return types.Part.from_bytes(data=data, mime_type=media.media_type)


def _wait_for_active_file(file: Any, get_file: Any, retry_delay: float = 10, max_retries: int = 20) -> Any:
    """Poll only pending files. A terminal state takes precedence over the retry limit."""
    import time

    from google.genai.types import FileState

    while True:
        match file.state:
            case FileState.ACTIVE:
                return file
            case FileState.FAILED:
                raise ValueError(f"GenAI file processing failed: {getattr(file, 'error', None) or file.name}")
            case _ if (name := file.name) is None:
                raise ValueError("Cannot poll a pending GenAI file without a file name")
            case _ if max_retries <= 0:
                raise Exception("Max retries reached. File upload has been started but is still pending")
        time.sleep(retry_delay)
        file = get_file(name=name)
        max_retries -= 1


_P = TypeVar("_P")


def upload_new_pdf_file(cls: Callable[..., _P], file_path: str, retry_delay: int = 10, max_retries: int = 20) -> _P:
    from google.genai import Client

    with _managed(client := Client()):
        file = client.files.upload(file=file_path)
        file = _wait_for_active_file(file, client.files.get, retry_delay, max_retries)
    return cls(source=file.uri, media_type=file.mime_type, data=None)


def load_existing_pdf_file(cls: Callable[..., _P], file_name: str) -> _P:
    from google.genai import Client, types

    with _managed(client := Client()):
        file = client.files.get(name=file_name)
    if file.source == types.FileSource.UPLOADED and file.state == types.FileState.ACTIVE:
        return cls(source=file.uri, media_type=file.mime_type, data=None)
    raise ValueError("We only support uploaded PDFs for now")


def uploaded_pdf_to_genai(pdf: PDF) -> Any:
    prefix = "https://generativelanguage.googleapis.com/v1beta/files/"
    if isinstance(pdf.source, str) and pdf.source.startswith(prefix):
        return _types().Part.from_uri(file_uri=pdf.source, mime_type=pdf.media_type)
    return pdf_to_genai(pdf)


def _detect_part(part: Any) -> Any:
    text = _unsigned_text(part)
    if text and isinstance(media := autodetect_media(text), (Image, Audio, PDF)):
        return media.to_genai()
    return part


def extract_multimodal_content(contents: list[Any], autodetect_images: bool = True) -> list[Any]:
    """Convert typed Google GenAI contents, auto-detecting media when needed."""
    types = _types()
    result: list[Any] = []
    for content in contents:
        match content:
            case types.File():
                result.append(content)
            case types.Content(parts=parts) if parts:
                # Preserve native subclasses and metadata, using a fresh list of parts.
                items = list(map(_detect_part, parts)) if autodetect_images else list(parts)
                result.append(content.model_copy(update={"parts": items}))
            case types.Content():
                raise ValueError("Content parts are empty")
            case _:
                raise ValueError(
                    f"Unsupported content type: {type(content)}. This should only be used for the Google types"
                )
    return result
