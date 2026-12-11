"""Vertexai SDK client bindings."""

from __future__ import annotations

import warnings
from typing import Any, TypeAlias, overload

import instructor as api
from instructor import _optional as optional
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.providers._clients import Async, Sync, bind, check_type, client_exports, require_sdk

_Client: TypeAlias = "optional.vertexai.GenerativeModel"

__getattr__ = client_exports(globals(), gm="vertexai.generative_models")


@overload
def from_vertexai(
    client: _Client, mode: Mode = ..., use_async: None = None, *, _async: Async, **kw: Any
) -> api.AsyncInstructor: ...


@overload
def from_vertexai(
    client: _Client, mode: Mode = ..., use_async: Sync | None = ..., *, _async: Sync = ..., **kw: Any
) -> api.Instructor: ...


@overload
def from_vertexai(
    client: _Client, mode: Mode = ..., use_async: Async = ..., *, _async: Sync = ..., **kw: Any
) -> api.AsyncInstructor: ...


def from_vertexai(
    client: _Client, mode: Mode = Mode.TOOLS, use_async: bool | None = None, **kwargs: Any
) -> api.Instructor | api.AsyncInstructor:
    from instructor.v2.core.registry import require_mode

    if kwargs.pop("_async", False):
        if use_async is not None:
            from instructor.v2.core.errors import ConfigurationError

            raise ConfigurationError("Cannot provide both '_async' and 'use_async'. Use 'use_async' instead.")
        warnings.warn("'_async' is deprecated. Use 'use_async' instead.", DeprecationWarning, stacklevel=2)
        use_async = True

    mode = require_mode(Provider.VERTEXAI, mode)
    sdk = require_sdk(__getattr__("gm"), "vertexai", "google-cloud-aiplatform")
    check_type(client, getattr(sdk, "GenerativeModel", None), "vertexai.generative_models.GenerativeModel")
    create = client.generate_content_async if use_async else client.generate_content
    return bind(__getattr__, Provider.VERTEXAI, mode, client, create, bool(use_async), kwargs)


__all__ = ["from_vertexai"]
