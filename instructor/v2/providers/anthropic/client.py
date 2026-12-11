"""Anthropic SDK client bindings."""

from __future__ import annotations

from typing import Any, Union, overload

import instructor as api
from instructor import _optional as sdk
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.providers._clients import bind, check_type, client_exports, require_sdk

_Sync = Union["sdk.anthropic.Anthropic", "sdk.anthropic.AnthropicBedrock", "sdk.anthropic.AnthropicVertex"]
_Async = Union[
    "sdk.anthropic.AsyncAnthropic", "sdk.anthropic.AsyncAnthropicBedrock", "sdk.anthropic.AsyncAnthropicVertex"
]


__getattr__ = client_exports(globals(), anthropic="anthropic")


@overload
def from_anthropic(
    client: _Sync, mode: Mode = Mode.TOOLS, beta: bool = False, model: str | None = None, **kwargs: Any
) -> api.Instructor: ...


@overload
def from_anthropic(
    client: _Async, mode: Mode = Mode.TOOLS, beta: bool = False, model: str | None = None, **kwargs: Any
) -> api.AsyncInstructor: ...


def from_anthropic(
    client: _Sync | _Async, mode: Mode = Mode.TOOLS, beta: bool = False, model: str | None = None, **kwargs: Any
) -> api.Instructor | api.AsyncInstructor:
    """Wrap Anthropic Messages, including Bedrock, Vertex and beta clients."""
    from instructor.v2.core.registry import require_mode

    anthropic = require_sdk(__getattr__("anthropic"), "anthropic")
    mode = require_mode(Provider.ANTHROPIC, mode)
    sync = (anthropic.Anthropic, anthropic.AnthropicBedrock, anthropic.AnthropicVertex)
    check_type(
        client, (*sync, anthropic.AsyncAnthropic, anthropic.AsyncAnthropicBedrock, anthropic.AsyncAnthropicVertex)
    )
    asynchronous = not isinstance(client, sync)
    messages = client.beta.messages if beta else client.messages
    return bind(
        __getattr__, Provider.ANTHROPIC, mode, client, messages.create, asynchronous, kwargs, default_model=model
    )
