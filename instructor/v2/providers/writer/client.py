"""v2 Writer client factory.

Creates Instructor instances for Writer using v2 hierarchical registry system.
Writer uses the writerai SDK with Writer and AsyncWriter clients.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, overload

from instructor.v2.core.client import AsyncInstructor, Instructor, _require_client
from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from instructor.v2.core.patch import patch_v2

# Ensure handlers are registered (decorators auto-register on import)
from instructor.v2.providers.writer import handlers  # noqa: F401

if TYPE_CHECKING:
    from writerai import AsyncWriter, Writer
else:
    try:
        from writerai import AsyncWriter, Writer
    except ImportError:
        AsyncWriter = None
        Writer = None


@overload
def from_writer(
    client: Writer,
    mode: Mode = Mode.TOOLS,
    model: str | None = None,
    **kwargs: Any,
) -> Instructor: ...


@overload
def from_writer(
    client: AsyncWriter,
    mode: Mode = Mode.TOOLS,
    model: str | None = None,
    **kwargs: Any,
) -> AsyncInstructor: ...


def from_writer(
    client: Writer | AsyncWriter,
    mode: Mode = Mode.TOOLS,
    model: str | None = None,
    **kwargs: Any,
) -> Instructor | AsyncInstructor:
    """Wrap a sync or async Writer SDK client for structured output.

    Completions use client.chat.chat.
    The model and extra options supply defaults for requests.
    Invalid clients raise ClientError. Unsupported modes raise ModeError.

    Examples:
        >>> from writerai import Writer
        >>> from instructor import Mode
        >>> from instructor.v2.providers.writer import from_writer
        >>>
        >>> client = Writer()
        >>> instructor_client = from_writer(client, mode=Mode.TOOLS)
        >>>
        >>> # Or use MD_JSON mode for text extraction
        >>> instructor_client = from_writer(client, mode=Mode.MD_JSON)
    """
    from instructor.v2.core.registry import require_mode

    if Writer is None or AsyncWriter is None:
        from instructor.v2.core.errors import ClientError

        raise ClientError(
            "writerai is not installed. Install it with: pip install writer-sdk"
        )

    mode = require_mode(Provider.WRITER, mode)

    _require_client(client, Writer, AsyncWriter)

    create = client.chat.chat

    wrapper = Instructor if isinstance(client, Writer) else AsyncInstructor
    return wrapper._from_sdk(
        patch_v2, client, create, Provider.WRITER, mode, kwargs, default_model=model
    )
