"""Mistral-specific multimodal encoders."""

from __future__ import annotations

from typing import Any

import instructor as api
from instructor.v2.core.media_http import is_http_url


def pdf_to_mistral(pdf: api.PDF) -> dict[str, Any]:
    if is_http_url(pdf.source) and not pdf.data:
        return {"type": "document_url", "document_url": pdf.source}
    raise ValueError("Mistral only supports document URLs for now")
