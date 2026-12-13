"""Anthropic-specific multimodal encoders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import instructor as api
from instructor._types import Payload
from instructor.v2.core.media_http import MAX_PDF_BYTES, _encode, fetch_remote_content, inline_data, is_http_url


def _block(media: api.Image | api.PDF, kind: str) -> Payload:
    data = media.data if media.data is not None else inline_data(media)
    return {"type": kind, "source": {"type": "base64", "media_type": media.media_type, "data": data}}


def image_to_anthropic(image: api.Image) -> Payload:
    if not image.data and is_http_url(image.source):
        image.data = image.url_to_base64(image.source)
    return _block(image, "image")


def _read_local_pdf(source: Any) -> bytes | None:
    try:
        path = Path(source)
        return path.read_bytes() if path.is_file() else None
    except (OSError, TypeError):
        return None


def pdf_to_anthropic(pdf: api.PDF) -> Payload:
    if not pdf.data:
        match pdf.source:
            case str() as url if url.startswith(("http://", "https://")):
                return {"type": "document", "source": {"type": "url", "url": url}}
            case url if is_http_url(url):
                pdf.data = _encode(fetch_remote_content(url, max_bytes=MAX_PDF_BYTES).content)
            case str() as uri if pdf.is_base64(uri):
                pdf.data = uri.partition(",")[2]
            case path if (content := _read_local_pdf(path)) is not None:
                pdf.data = _encode(content)
            case _:
                raise ValueError("PDF data is missing for base64 encoding.")
    return _block(pdf, "document")


def image_with_cache_control_to_anthropic(image: api.ImageWithCacheControl) -> Payload:
    result = image_to_anthropic(image)
    if image.cache_control:
        result["cache_control"] = image.cache_control
    return result


def pdf_with_cache_control_to_anthropic(pdf: api.PDF) -> Payload:
    result = pdf_to_anthropic(pdf)
    result["cache_control"] = {"type": "ephemeral"}
    return result


def audio_to_anthropic(_audio: api.Audio) -> Payload:
    raise NotImplementedError("Anthropic is not supported yet")
