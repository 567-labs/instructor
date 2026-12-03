"""v2 Mistral client factory.

Creates Instructor instances for Mistral AI using v2 hierarchical registry system.

Mistral has a unique API structure:
- Single client class (Mistral) with both sync and async methods
- Uses `chat.complete()` / `chat.complete_async()` for completions
- Uses `chat.stream()` / `chat.stream_async()` for streaming
- The `use_async` parameter determines which methods to use
"""

from __future__ import annotations

from instructor.v2.providers._mistral_sdk import (
    load_mistral_client_type as _load_mistral_client_type,
)
from typing import Any, Literal, Protocol, overload

from instructor.v2.core.client import AsyncInstructor, Instructor
from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from instructor.v2.core.patch import patch_v2

# Ensure handlers are registered (decorators auto-register on import)
from instructor.v2.providers.mistral import handlers  # noqa: F401


class _MistralClient(Protocol):
    chat: Any


Mistral = _load_mistral_client_type()


@overload
def from_mistral(
    client: _MistralClient,
    mode: Mode = Mode.TOOLS,
    use_async: Literal[False] = False,
    model: str | None = None,
    **kwargs: Any,
) -> Instructor: ...


@overload
def from_mistral(
    client: _MistralClient,
    mode: Mode = Mode.TOOLS,
    use_async: Literal[True] = True,
    model: str | None = None,
    **kwargs: Any,
) -> AsyncInstructor: ...


@overload
def from_mistral(
    client: _MistralClient,
    mode: Mode = Mode.TOOLS,
    use_async: bool = False,
    model: str | None = None,
    **kwargs: Any,
) -> Instructor | AsyncInstructor: ...


def from_mistral(
    client: _MistralClient,
    mode: Mode = Mode.TOOLS,
    use_async: bool = False,
    model: str | None = None,
    **kwargs: Any,
) -> Instructor | AsyncInstructor:
    """Wrap a Mistral SDK client for structured output.

    Set use_async=True to use the SDK’s async completion and stream methods.
    The model and extra options supply defaults for requests.
    Invalid clients raise ClientError. Unsupported modes raise ModeError.

    Examples:
        >>> try:
        ...     from mistralai.client import Mistral  # mistralai 2.x
        ... except ImportError:
        ...     from mistralai import Mistral  # mistralai 1.x
        >>> from instructor import Mode
        >>> from instructor.v2.providers.mistral import from_mistral
        >>>
        >>> client = Mistral(api_key="...")
        >>> instructor_client = from_mistral(client, mode=Mode.TOOLS)
        >>>
        >>> # Or use async mode
        >>> async_client = from_mistral(client, mode=Mode.TOOLS, use_async=True)
        >>>
        >>> # Or use structured outputs
        >>> instructor_client = from_mistral(client, mode=Mode.JSON_SCHEMA)
    """
    from instructor.v2.core.registry import require_mode

    if Mistral is None:
        from instructor.v2.core.errors import ClientError

        raise ClientError(
            "mistralai is not installed. Install it with: pip install mistralai"
        )

    mode = require_mode(Provider.MISTRAL, mode)

    # Validate client type
    if not isinstance(client, Mistral):
        from instructor.v2.core.errors import ClientError

        raise ClientError(
            f"Client must be an instance of mistralai.Mistral. "
            f"Got: {type(client).__name__}"
        )

    # Create wrapper functions for Mistral's unique API
    if use_async:

        async def async_wrapper(*args: Any, **wrapper_kwargs: Any) -> Any:
            """Async wrapper that handles streaming."""
            if wrapper_kwargs.pop("stream", False):
                return await client.chat.stream_async(*args, **wrapper_kwargs)
            return await client.chat.complete_async(*args, **wrapper_kwargs)

        create = async_wrapper
        wrapper = AsyncInstructor
    else:

        def sync_wrapper(*args: Any, **wrapper_kwargs: Any) -> Any:
            """Sync wrapper that handles streaming."""
            if wrapper_kwargs.pop("stream", False):
                return client.chat.stream(*args, **wrapper_kwargs)
            return client.chat.complete(*args, **wrapper_kwargs)

        create = sync_wrapper
        wrapper = Instructor

    return wrapper._from_sdk(
        patch_v2, client, create, Provider.MISTRAL, mode, kwargs, default_model=model
    )
