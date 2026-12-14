"""Resolve the optional Mistral SDK without importing provider handlers."""

from __future__ import annotations

import importlib
from typing import Any

from instructor._optional import _check_import_error


def load_mistral_client_type() -> type[Any] | None:
    for name in ("mistralai.client", "mistralai"):
        try:
            module = importlib.import_module(name)
        except ImportError as exc:
            _check_import_error(name, exc)
            continue
        if isinstance(client := getattr(module, "Mistral", None), type):
            return client
    return None
