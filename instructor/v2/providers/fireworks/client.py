"""v2 Fireworks client factory.

Creates Instructor instances for Fireworks using v2 hierarchical registry system.
Fireworks uses an OpenAI-compatible API, so the client factory follows the same pattern.
"""

from __future__ import annotations

import inspect

from typing import TYPE_CHECKING, Any, overload

from instructor.v2.core.client import AsyncInstructor, Instructor, _require_client
from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from instructor.v2.core.patch import patch_v2

# Ensure handlers are registered (decorators auto-register on import)
# Fireworks uses OpenAI-compatible API, so handlers are registered via OpenAI handlers
from instructor.v2.providers.openai import handlers  # noqa: F401

_async_create_method = "create"
if TYPE_CHECKING:
    from fireworks.client import AsyncFireworks, Fireworks
else:
    try:
        from fireworks import AsyncFireworks, Fireworks
    except ImportError:
        _async_create_method = "acreate"
        try:
            from fireworks.client import AsyncFireworks, Fireworks
        except ImportError:
            AsyncFireworks = None
            Fireworks = None


@overload
def from_fireworks(
    client: Fireworks,
    mode: Mode = Mode.TOOLS,
    model: str | None = None,
    **kwargs: Any,
) -> Instructor: ...


@overload
def from_fireworks(
    client: AsyncFireworks,
    mode: Mode = Mode.TOOLS,
    model: str | None = None,
    **kwargs: Any,
) -> AsyncInstructor: ...


def from_fireworks(
    client: Fireworks | AsyncFireworks,
    mode: Mode = Mode.TOOLS,
    model: str | None = None,
    **kwargs: Any,
) -> Instructor | AsyncInstructor:
    """Wrap a sync or async Fireworks SDK client for structured output.

    Accepts both current and legacy Fireworks clients.
    The model and extra options supply defaults for requests.
    Invalid clients raise ClientError. Unsupported modes raise ModeError.

    Examples:
        >>> from fireworks.client import Fireworks
        >>> from instructor import Mode
        >>> from instructor.v2.providers.fireworks import from_fireworks
        >>>
        >>> client = Fireworks()
        >>> instructor_client = from_fireworks(client, mode=Mode.TOOLS)
        >>>
        >>> # Or use MD_JSON mode for text extraction
        >>> instructor_client = from_fireworks(client, mode=Mode.MD_JSON)
    """
    from instructor.v2.core.registry import require_mode

    if Fireworks is None or AsyncFireworks is None:
        from instructor.v2.core.errors import ClientError

        raise ClientError(
            "fireworks is not installed. Install it with: pip install fireworks-ai"
        )

    mode = require_mode(Provider.FIREWORKS, mode)

    _require_client(client, Fireworks, AsyncFireworks)

    if isinstance(client, AsyncFireworks):
        completions = client.chat.completions
        sdk_create = getattr(completions, _async_create_method)

        async def async_create(*args: Any, **create_kwargs: Any) -> Any:
            # Fireworks 0.x defaults to streaming when this argument is omitted.
            create_kwargs.setdefault("stream", False)
            response = sdk_create(*args, **create_kwargs)
            return await response if inspect.isawaitable(response) else response

        create = async_create
    else:
        create = client.chat.completions.create

    wrapper = Instructor if isinstance(client, Fireworks) else AsyncInstructor
    return wrapper._from_sdk(
        patch_v2, client, create, Provider.FIREWORKS, mode, kwargs, default_model=model
    )
