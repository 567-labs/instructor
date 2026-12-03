"""v2 Cerebras client factory.

Creates Instructor instances for Cerebras using v2 hierarchical registry system.
Cerebras uses an OpenAI-compatible API, so the client factory follows the same pattern.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, overload

from instructor.v2.core.client import AsyncInstructor, Instructor, _require_client
from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from instructor.v2.core.patch import patch_v2

# Ensure handlers are registered (decorators auto-register on import)
# Cerebras uses OpenAI-compatible API, so handlers are registered via OpenAI handlers
from instructor.v2.providers.openai import handlers  # noqa: F401

if TYPE_CHECKING:
    from cerebras.cloud.sdk import AsyncCerebras, Cerebras
else:
    try:
        from cerebras.cloud.sdk import AsyncCerebras, Cerebras
    except ImportError:
        AsyncCerebras = None
        Cerebras = None


@overload
def from_cerebras(
    client: Cerebras,
    mode: Mode = Mode.TOOLS,
    model: str | None = None,
    **kwargs: Any,
) -> Instructor: ...


@overload
def from_cerebras(
    client: AsyncCerebras,
    mode: Mode = Mode.TOOLS,
    model: str | None = None,
    **kwargs: Any,
) -> AsyncInstructor: ...


def from_cerebras(
    client: Cerebras | AsyncCerebras,
    mode: Mode = Mode.TOOLS,
    model: str | None = None,
    **kwargs: Any,
) -> Instructor | AsyncInstructor:
    """Wrap a sync or async Cerebras SDK client for structured output.

    The model and extra options supply defaults for requests.
    Invalid clients raise ClientError. Unsupported modes raise ModeError.

    Examples:
        >>> from cerebras.cloud.sdk import Cerebras
        >>> from instructor import Mode
        >>> from instructor.v2.providers.cerebras import from_cerebras
        >>>
        >>> client = Cerebras()
        >>> instructor_client = from_cerebras(client, mode=Mode.TOOLS)
        >>>
        >>> # Or use MD_JSON mode for text extraction
        >>> instructor_client = from_cerebras(client, mode=Mode.MD_JSON)
    """
    from instructor.v2.core.registry import require_mode

    if Cerebras is None or AsyncCerebras is None:
        from instructor.v2.core.errors import ClientError

        raise ClientError(
            "cerebras is not installed. Install it with: pip install cerebras-cloud-sdk"
        )

    mode = require_mode(Provider.CEREBRAS, mode)

    _require_client(client, Cerebras, AsyncCerebras)

    create = client.chat.completions.create

    wrapper = Instructor if isinstance(client, Cerebras) else AsyncInstructor
    return wrapper._from_sdk(
        patch_v2, client, create, Provider.CEREBRAS, mode, kwargs, default_model=model
    )
