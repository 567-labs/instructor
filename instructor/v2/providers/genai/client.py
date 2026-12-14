from __future__ import annotations

from typing import Any, TypeAlias, overload

from typing_extensions import Unpack

import instructor as api
from instructor import _optional as optional
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.providers._clients import Async, Options, Sync, bind, check_type, client_exports, require_sdk

_Client: TypeAlias = "optional.genai.Client"

__getattr__ = client_exports(globals(), Client="google.genai:Client")


@overload
def from_genai(
    client: _Client, mode: Mode = ..., *, use_async: Async, model: str | None = None, **kw: Unpack[Options]
) -> api.AsyncInstructor: ...


@overload
def from_genai(
    client: _Client, mode: Mode = ..., *, use_async: Sync = ..., model: str | None = None, **kw: Unpack[Options]
) -> api.Instructor: ...


def from_genai(
    client: _Client, mode: Mode = Mode.TOOLS, *, use_async: bool = False, model: str | None = None, **kwargs: Any
) -> api.Instructor | api.AsyncInstructor:
    """Create a v2 Instructor client from a google.genai.Client instance."""
    sdk_type = require_sdk(__getattr__("Client"), Provider.GENAI)
    check_type(client, sdk_type, "google.genai.Client")

    def generate(*_args: Any, **options: Any):
        models = client.aio.models if use_async else client.models
        model_name = options.pop("model", None) or model or ""
        method = models.generate_content_stream if options.pop("stream", False) else models.generate_content
        return method(model=model_name, **options)

    return bind(__getattr__, Provider.GENAI, mode, client, generate, use_async, kwargs, default_model=model)
