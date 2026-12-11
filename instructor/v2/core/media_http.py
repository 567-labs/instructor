"""Remote transport is optional for local and inline media."""

from __future__ import annotations

from base64 import b64encode
from typing import TYPE_CHECKING, TypeGuard

from instructor._optional import require

if TYPE_CHECKING:
    from .multimodal import PDF, Image
    from .remote import RemoteContent

MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_PDF_BYTES = 50 * 1024 * 1024


def _encode(content: bytes) -> str:
    return b64encode(content).decode("ascii")


def inline_data(media: Image | PDF, missing: str = "Image data is missing for base64 encoding.") -> str:
    if media.data:
        return media.data
    if isinstance(source := media.source, str) and media.is_base64(source):
        return source.partition(",")[2]
    raise ValueError(missing)


def is_http_url(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and value[:8].lower().startswith(("http://", "https://"))


def _normalize_media_type(media_type: str | None) -> str | None:
    return None if media_type is None else media_type.partition(";")[0].strip().lower()


def fetch_remote_content(url: str, *, max_bytes: int, timeout: float = 30) -> RemoteContent:
    require("requests", "media")
    from .remote import fetch_remote_content as fetch

    return fetch(url, max_bytes=max_bytes, timeout=timeout)


def probe_remote_content_type(url: str, *, timeout: float = 30) -> str | None:
    require("requests", "media")
    from .remote import probe_remote_content_type as probe

    return probe(url, timeout=timeout)
