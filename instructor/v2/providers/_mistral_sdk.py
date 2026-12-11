"""Resolve the optional Mistral SDK without importing provider handlers."""

from __future__ import annotations

import importlib
from typing import Any

from instructor._optional import _is_missing


def load_mistral_client_type() -> type[Any] | None:
    for name in ("mistralai.client", "mistralai"):
        try:
            module = importlib.import_module(name)
        except ImportError as exc:
            if not _is_missing(name, exc):
                raise
            continue
        client = getattr(module, "Mistral", None)
        if isinstance(client, type):
            return client
    return None
