"""Anthropic SDK client bindings."""

from __future__ import annotations

from typing import Any, Union, overload

from typing_extensions import Unpack

import instructor as api
from instructor import _optional as sdk
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.providers._clients import Options, bind, check_type, client_exports, require_sdk

_Sync = Union["sdk.anthropic.Anthropic", "sdk.anthropic.AnthropicBedrock", "sdk.anthropic.AnthropicVertex"]
_Async = Union[
    "sdk.anthropic.AsyncAnthropic", "sdk.anthropic.AsyncAnthropicBedrock", "sdk.anthropic.AsyncAnthropicVertex"
]


__getattr__ = client_exports(globals(), anthropic="anthropic")


@overload
def from_anthropic(
    client: _Sync, mode: Mode = ..., beta: bool = ..., model: str | None = None, **kw: Unpack[Options]
) -> api.Instructor: ...


@overload
def from_anthropic(
    client: _Async, mode: Mode = ..., beta: bool = ..., model: str | None = None, **kw: Unpack[Options]
) -> api.AsyncInstructor: ...


def from_anthropic(
    client: _Sync | _Async, mode: Mode = Mode.TOOLS, beta: bool = False, model: str | None = None, **kwargs: Any
) -> api.Instructor | api.AsyncInstructor:
    """Wrap Anthropic Messages, including Bedrock, Vertex and beta clients."""
    anthropic = require_sdk(__getattr__("anthropic"), Provider.ANTHROPIC)
    sync = (anthropic.Anthropic, anthropic.AnthropicBedrock, anthropic.AnthropicVertex)
    check_type(
        client, (*sync, anthropic.AsyncAnthropic, anthropic.AsyncAnthropicBedrock, anthropic.AsyncAnthropicVertex)
    )
    asynchronous = not isinstance(client, sync)
    kwargs.setdefault("max_tokens", 4096)
    create = "beta.messages.create" if beta else "messages.create"
    return bind(__getattr__, Provider.ANTHROPIC, mode, client, create, asynchronous, kwargs, default_model=model)
