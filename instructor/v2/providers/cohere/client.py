"""Cohere SDK client bindings."""

from __future__ import annotations

from typing import Any, overload

import instructor as api
from instructor import _optional as optional
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.providers._clients import bind, check_type, client_exports, require_sdk

__getattr__ = client_exports(globals(), cohere="cohere")


@overload
def from_cohere(
    client: optional.cohere.Client | optional.cohere.ClientV2, mode: Mode = Mode.TOOLS, **kwargs: Any
) -> api.Instructor: ...


@overload
def from_cohere(
    client: optional.cohere.AsyncClient | optional.cohere.AsyncClientV2, mode: Mode = Mode.TOOLS, **kwargs: Any
) -> api.AsyncInstructor: ...


def from_cohere(client: Any, mode: Mode = Mode.TOOLS, **kwargs: Any) -> api.Instructor | api.AsyncInstructor:
    """Bind the matching version of Cohere's chat and streaming API."""
    from instructor.v2.core.registry import require_mode

    cohere = require_sdk(__getattr__("cohere"), "cohere")
    mode = require_mode(Provider.COHERE, mode)

    check_type(client, (cohere.Client, cohere.AsyncClient, cohere.ClientV2, cohere.AsyncClientV2))

    # Detect client version for request formatting
    v2 = isinstance(client, (cohere.ClientV2, cohere.AsyncClientV2))
    kwargs["_cohere_client_version"] = "v2" if v2 else "v1"
    is_async = isinstance(client, (cohere.AsyncClient, cohere.AsyncClientV2))

    def chat(*args: Any, **options: Any):
        method = client.chat_stream if options.pop("stream", False) else client.chat
        return method(*args, **options)

    return bind(__getattr__, Provider.COHERE, mode, client, chat, is_async, kwargs)
