"""Gemini SDK client bindings."""

from __future__ import annotations

from typing import Any, overload

import instructor as api
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.providers._clients import Async, Sync, bind, check_type, client_exports, require_sdk

__getattr__ = client_exports(globals(), genai="google.generativeai")


@overload
def from_gemini(client: Any, mode: Mode = ..., use_async: Sync = False, **kw: Any) -> api.Instructor: ...


@overload
def from_gemini(client: Any, mode: Mode = ..., use_async: Async = ..., **kw: Any) -> api.AsyncInstructor: ...


def from_gemini(
    client: Any, mode: Mode = Mode.MD_JSON, use_async: bool = False, **kwargs: Any
) -> api.Instructor | api.AsyncInstructor:
    from instructor.v2.core.registry import require_mode

    mode = require_mode(Provider.GEMINI, mode)
    sdk = require_sdk(__getattr__("genai"), "google-generativeai")
    check_type(client, getattr(sdk, "GenerativeModel", None), "genai.GenerativeModel")
    create = client.generate_content_async if use_async else client.generate_content
    return bind(__getattr__, Provider.GEMINI, mode, client, create, bool(use_async), kwargs)


__all__ = ["from_gemini"]
