"""Litellm SDK client bindings."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, TypeVar, overload

from typing_extensions import Unpack

import instructor as api
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.providers._clients import Async, Options, Sync, bind, client_exports

T_Retval = TypeVar("T_Retval")
_Call = Callable[..., object]
_AsyncCall = Callable[..., Awaitable[T_Retval]]

__getattr__ = client_exports(globals())


@overload
def from_litellm(
    completion: _Call, mode: Mode = ..., *, async_client: Async, **kw: Unpack[Options]
) -> api.AsyncInstructor: ...


@overload
def from_litellm(
    completion: _AsyncCall, mode: Mode = ..., *, async_client: None = None, **kw: Unpack[Options]
) -> api.AsyncInstructor: ...


@overload
def from_litellm(
    completion: _Call, mode: Mode = ..., *, async_client: Sync | None = None, **kw: Unpack[Options]
) -> api.Instructor: ...


def from_litellm(
    completion: _Call, mode: Mode = Mode.TOOLS, *, async_client: bool | None = None, **kwargs: Any
) -> api.Instructor | api.AsyncInstructor:
    """Create an Instructor client from a LiteLLM completion function."""
    if async_client is None:
        from instructor.v2.core.utils import is_async

        async_client = is_async(completion)
    return bind(__getattr__, Provider.LITELLM, mode, None, completion, async_client, kwargs)
