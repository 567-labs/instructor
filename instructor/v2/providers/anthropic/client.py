"""v2 Anthropic client factory.

Creates Instructor instances using v2 hierarchical registry system.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, overload

from instructor.v2.core.client import AsyncInstructor, Instructor, _require_client
from instructor.v2.core.errors import ClientError
from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from instructor.v2.core.patch import patch_v2

# Ensure handlers are registered (decorators auto-register on import)
from instructor.v2.providers.anthropic import handlers  # noqa: F401

if TYPE_CHECKING:
    import anthropic
else:
    try:
        import anthropic
    except ImportError:
        anthropic = None


@overload
def from_anthropic(
    client: (
        anthropic.Anthropic | anthropic.AnthropicBedrock | anthropic.AnthropicVertex
    ),
    mode: Mode = Mode.TOOLS,
    beta: bool = False,
    model: str | None = None,
    **kwargs: Any,
) -> Instructor: ...


@overload
def from_anthropic(
    client: (
        anthropic.AsyncAnthropic
        | anthropic.AsyncAnthropicBedrock
        | anthropic.AsyncAnthropicVertex
    ),
    mode: Mode = Mode.TOOLS,
    beta: bool = False,
    model: str | None = None,
    **kwargs: Any,
) -> AsyncInstructor: ...


def from_anthropic(
    client: (
        anthropic.Anthropic
        | anthropic.AsyncAnthropic
        | anthropic.AnthropicBedrock
        | anthropic.AsyncAnthropicBedrock
        | anthropic.AsyncAnthropicVertex
        | anthropic.AnthropicVertex
    ),
    mode: Mode = Mode.TOOLS,
    beta: bool = False,
    model: str | None = None,
    **kwargs: Any,
) -> Instructor | AsyncInstructor:
    """Wrap a sync or async Anthropic SDK client for structured output.

    Bedrock and Vertex clients are supported. Set beta=True to use beta.messages.
    The model and extra options supply defaults for requests.
    Invalid clients raise ClientError. Unsupported modes raise ModeError.

    Examples:
        >>> import anthropic
        >>> from instructor import Mode
        >>> from instructor.v2.providers.anthropic import from_anthropic
        >>>
        >>> client = anthropic.Anthropic()
        >>> instructor_client = from_anthropic(client, mode=Mode.TOOLS)
        >>>
        >>> # Or use JSON mode
        >>> instructor_client = from_anthropic(client, mode=Mode.JSON)
    """
    from instructor.v2.core.registry import require_mode

    if anthropic is None:
        raise ClientError(
            "anthropic is not installed. Install it with: pip install anthropic"
        )

    mode = require_mode(Provider.ANTHROPIC, mode)

    _require_client(
        client,
        anthropic.Anthropic,
        anthropic.AsyncAnthropic,
        anthropic.AnthropicBedrock,
        anthropic.AnthropicVertex,
        anthropic.AsyncAnthropicBedrock,
        anthropic.AsyncAnthropicVertex,
    )

    if beta:
        create = client.beta.messages.create
    else:
        create = client.messages.create

    wrapper = (
        Instructor
        if isinstance(
            client,
            (
                anthropic.Anthropic,
                anthropic.AnthropicBedrock,
                anthropic.AnthropicVertex,
            ),
        )
        else AsyncInstructor
    )
    return wrapper._from_sdk(
        patch_v2, client, create, Provider.ANTHROPIC, mode, kwargs, default_model=model
    )
