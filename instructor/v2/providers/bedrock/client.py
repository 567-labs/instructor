"""Bedrock SDK client bindings."""

from __future__ import annotations

from typing import Any, TypeAlias, overload

import instructor as api
from instructor import _optional as optional
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.providers._clients import Async, Sync, bind, check_type, client_exports, require_sdk

_Client: TypeAlias = "optional.bedrock.BaseClient"

__getattr__ = client_exports(globals(), BaseClient="botocore.client:BaseClient")


@overload
def from_bedrock(
    client: _Client, mode: Mode = ..., async_client: Sync = False, model: str | None = None, **kw: Any
) -> api.Instructor: ...


@overload
def from_bedrock(
    client: _Client, mode: Mode = ..., async_client: Async = ..., model: str | None = None, **kw: Any
) -> api.AsyncInstructor: ...


def from_bedrock(
    client: _Client, mode: Mode = Mode.TOOLS, async_client: bool = False, model: str | None = None, **kwargs: Any
) -> api.Instructor | api.AsyncInstructor:
    """Wrap boto3 Converse. Async calls run outside the event loop."""
    from instructor.v2.core.registry import require_mode

    sdk_type = require_sdk(__getattr__("BaseClient"), "botocore", "boto3")
    mode = require_mode(Provider.BEDROCK, mode)
    check_type(client, sdk_type, "botocore.client.BaseClient")

    async def converse(**options: Any) -> Any:
        # boto3 is synchronous. Keep its I/O off the caller's event loop.
        from asyncio import to_thread

        return await to_thread(client.converse, **options)

    create = converse if async_client else client.converse
    return bind(__getattr__, Provider.BEDROCK, mode, client, create, async_client, kwargs, default_model=model)


def _runtime_client(api_key: str | None, aws_kwargs: dict[str, Any]) -> Any:
    import boto3

    if api_key is None:
        return boto3.client("bedrock-runtime", **aws_kwargs)

    from botocore.session import get_session

    try:
        from botocore.tokens import ScopedEnvTokenProvider
    except ImportError as exc:
        from instructor.v2.core.errors import ConfigurationError

        raise ConfigurationError("Install the instructor[bedrock] extra to use Bedrock API keys.") from exc

    session = get_session()
    session.register_component(
        "token_provider", ScopedEnvTokenProvider(session, environ={"AWS_BEARER_TOKEN_BEDROCK": api_key})
    )
    return boto3.Session(botocore_session=session).client("bedrock-runtime", **aws_kwargs)


__all__ = ["from_bedrock"]
