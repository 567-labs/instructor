"""OpenAI-specific multimodal encoders."""

from __future__ import annotations

import instructor as api
from instructor._types import Payload
from instructor.v2.core.media_http import MAX_PDF_BYTES, _encode, fetch_remote_content, inline_data, is_http_url
from instructor.v2.core.mode import RESPONSES_MODES as RESPONSES_MODES
from instructor.v2.core.mode import Mode

_AUDIO_FORMAT = {"audio/mp3": "mp3", "audio/mpeg": "mp3", "audio/mpga": "mp3", "audio/wav": "wav", "audio/x-wav": "wav"}


def image_to_openai(image: api.Image, mode: Mode) -> Payload:
    url = image.source if is_http_url(image.source) else f"data:{image.media_type};base64,{inline_data(image)}"
    if mode in RESPONSES_MODES:
        return {"type": "input_image", "image_url": url}
    return {"type": "image_url", "image_url": {"url": url}}


def audio_to_openai(audio: api.Audio, mode: Mode) -> Payload:
    if mode in RESPONSES_MODES:
        raise ValueError("OpenAI Responses doesn't support audio")

    mime = (getattr(audio, "media_type", None) or "unknown").lower()
    if (fmt := _AUDIO_FORMAT.get(mime)) is None:
        raise ValueError(f"Unsupported OpenAI audio format: {mime}. Expected WAV or MP3.")
    return {"type": "input_audio", "input_audio": {"data": audio.data, "format": fmt}}


def _filename(pdf: api.PDF) -> str:
    name = pdf.source if isinstance(pdf.source, str) else pdf.source.name
    # Keep signed URLs and large data URIs out of upload metadata.
    if len(name) > 255 or (is_http_url(name) and any(marker in name for marker in "?#@")):
        return "document.pdf"
    return name


def pdf_to_openai(pdf: api.PDF, mode: Mode) -> Payload:
    source = pdf.source
    if not pdf.data and is_http_url(source):
        data = _encode(fetch_remote_content(source, max_bytes=MAX_PDF_BYTES, timeout=30).content)
    else:
        data = inline_data(pdf, "PDF data is missing for base64 encoding.")
    file = {"filename": _filename(pdf), "file_data": f"data:{pdf.media_type};base64,{data}"}
    if mode in RESPONSES_MODES:
        return {"type": "input_file", **file}
    return {"type": "file", "file": file}
