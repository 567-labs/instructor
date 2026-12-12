"""OpenAI-specific multimodal encoders."""

from __future__ import annotations

import instructor as api
from instructor._types import Payload
from instructor.v2.core.media_http import MAX_PDF_BYTES, _encode, fetch_remote_content, inline_data, is_http_url
from instructor.v2.core.mode import RESPONSES_MODES as RESPONSES_MODES
from instructor.v2.core.mode import Mode


def image_to_openai(image: api.Image, mode: Mode) -> Payload:
    url = image.source if is_http_url(image.source) else f"data:{image.media_type};base64,{inline_data(image)}"
    if mode in RESPONSES_MODES:
        return {"type": "input_image", "image_url": url}
    return {"type": "image_url", "image_url": {"url": url}}


def audio_to_openai(audio: api.Audio, mode: Mode) -> Payload:
    if mode in RESPONSES_MODES:
        raise ValueError("OpenAI Responses doesn't support audio")

    # Chat Completions accepts only WAV or MP3. Reject other formats instead of
    # sending mislabeled bytes that the API cannot decode.
    mime = (getattr(audio, "media_type", "") or "").lower()
    if mime in {"audio/mp3", "audio/mpeg", "audio/mpga"}:
        fmt = "mp3"
    elif mime in {"audio/wav", "audio/x-wav"}:
        fmt = "wav"
    else:
        raise ValueError(f"Unsupported OpenAI audio format: {mime or 'unknown'}. Expected WAV or MP3.")
    return {"type": "input_audio", "input_audio": {"data": audio.data, "format": fmt}}


def pdf_to_openai(pdf: api.PDF, mode: Mode) -> Payload:
    source = pdf.source
    if not pdf.data and is_http_url(source):
        data = _encode(fetch_remote_content(source, max_bytes=MAX_PDF_BYTES, timeout=30).content)
    else:
        data = inline_data(pdf, "PDF data is missing for base64 encoding.")
    name = source if isinstance(source, str) else source.name
    # Preserve short names. A data URI can contain megabytes, and signed URLs contain secrets.
    if len(name) > 255 or (is_http_url(name) and ("?" in name or "#" in name or "@" in name)):
        name = "document.pdf"
    file = {"filename": name, "file_data": f"data:{pdf.media_type};base64,{data}"}
    if mode in RESPONSES_MODES:
        return {"type": "input_file", **file}
    return {"type": "file", "file": file}
