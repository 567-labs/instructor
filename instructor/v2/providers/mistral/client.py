"""Mistral SDK client bindings."""

from __future__ import annotations

from typing import Any, Protocol, overload

import instructor as api
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.providers._clients import Async, Sync, bind, check_type, client_exports, require_sdk
from instructor.v2.providers._mistral_sdk import load_mistral_client_type as _load_mistral_client_type


class _MistralClient(Protocol):
    chat: Any


__getattr__ = client_exports(globals(), Mistral=_load_mistral_client_type)


@overload
def from_mistral(
    client: _MistralClient, mode: Mode = ..., use_async: Sync = False, model: str | None = None, **kw: Any
) -> api.Instructor: ...


@overload
def from_mistral(
    client: _MistralClient, mode: Mode = ..., use_async: Async = ..., model: str | None = None, **kw: Any
) -> api.AsyncInstructor: ...


def from_mistral(
    client: _MistralClient, mode: Mode = Mode.TOOLS, use_async: bool = False, model: str | None = None, **kwargs: Any
) -> api.Instructor | api.AsyncInstructor:
    """Wrap a Mistral SDK client for structured output."""
    from instructor.v2.core.registry import require_mode

    sdk_type = require_sdk(__getattr__("Mistral"), "mistralai")
    mode = require_mode(Provider.MISTRAL, mode)
    check_type(client, sdk_type, "mistralai.Mistral")

    def chat(*args: Any, **options: Any):
        name = "stream" if options.pop("stream", False) else "complete"
        method = getattr(client.chat, name + "_async" if use_async else name)
        return method(*args, **options)

    return bind(__getattr__, Provider.MISTRAL, mode, client, chat, use_async, kwargs, default_model=model)
