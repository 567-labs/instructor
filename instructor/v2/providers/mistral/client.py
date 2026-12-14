"""Mistral SDK client bindings."""

from __future__ import annotations

from typing import Any, Protocol, overload

from typing_extensions import Unpack

import instructor as api
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.providers._clients import Async, Options, Sync, bind, check_type, client_exports, require_sdk
from instructor.v2.providers._mistral_sdk import load_mistral_client_type as _load_mistral_client_type


class _Client(Protocol):
    chat: Any


__getattr__ = client_exports(globals(), Mistral=_load_mistral_client_type)


@overload
def from_mistral(
    client: _Client, mode: Mode = ..., use_async: Sync = ..., model: str | None = None, **kw: Unpack[Options]
) -> api.Instructor: ...


@overload
def from_mistral(
    client: _Client, mode: Mode = ..., use_async: Async = ..., model: str | None = None, **kw: Unpack[Options]
) -> api.AsyncInstructor: ...


def from_mistral(
    client: _Client, mode: Mode = Mode.TOOLS, use_async: bool = False, model: str | None = None, **kwargs: Any
) -> api.Instructor | api.AsyncInstructor:
    """Wrap a Mistral SDK client for structured output."""
    sdk_type = require_sdk(__getattr__("Mistral"), Provider.MISTRAL)
    check_type(client, sdk_type, "mistralai.Mistral")

    def chat(*args: Any, **options: Any):
        name = "stream" if options.pop("stream", False) else "complete"
        method = getattr(client.chat, name + "_async" if use_async else name)
        return method(*args, **options)

    return bind(__getattr__, Provider.MISTRAL, mode, client, chat, use_async, kwargs, default_model=model)
