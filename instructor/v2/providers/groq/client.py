"""v2 Groq client factory.

Creates Instructor instances for Groq using v2 hierarchical registry system.
Groq uses an OpenAI-compatible API, so the client factory follows the same pattern.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, overload

from instructor.v2.core.client import AsyncInstructor, Instructor, _require_client
from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from instructor.v2.core.patch import patch_v2

# Ensure handlers are registered (decorators auto-register on import)
# Groq uses OpenAI-compatible API, so handlers are registered via OpenAI handlers
from instructor.v2.providers.openai import handlers  # noqa: F401

if TYPE_CHECKING:
    import groq
else:
    try:
        import groq
    except ImportError:
        groq = None


@overload
def from_groq(
    client: groq.Groq,
    mode: Mode = Mode.TOOLS,
    model: str | None = None,
    **kwargs: Any,
) -> Instructor: ...


@overload
def from_groq(
    client: groq.AsyncGroq,
    mode: Mode = Mode.TOOLS,
    model: str | None = None,
    **kwargs: Any,
) -> AsyncInstructor: ...


def from_groq(
    client: groq.Groq | groq.AsyncGroq,
    mode: Mode = Mode.TOOLS,
    model: str | None = None,
    **kwargs: Any,
) -> Instructor | AsyncInstructor:
    """Wrap a sync or async Groq SDK client for structured output.

    The model and extra options supply defaults for requests.
    Invalid clients raise ClientError. Unsupported modes raise ModeError.

    Examples:
        >>> import groq
        >>> from instructor import Mode
        >>> from instructor.v2.providers.groq import from_groq
        >>>
        >>> client = groq.Groq()
        >>> instructor_client = from_groq(client, mode=Mode.TOOLS)
        >>>
        >>> # Or use MD_JSON mode for text extraction
        >>> instructor_client = from_groq(client, mode=Mode.MD_JSON)
    """
    from instructor.v2.core.registry import require_mode

    if groq is None:
        from instructor.v2.core.errors import ClientError

        raise ClientError("groq is not installed. Install it with: pip install groq")

    mode = require_mode(Provider.GROQ, mode)

    _require_client(client, groq.Groq, groq.AsyncGroq)

    create = client.chat.completions.create

    wrapper = Instructor if isinstance(client, groq.Groq) else AsyncInstructor
    return wrapper._from_sdk(
        patch_v2, client, create, Provider.GROQ, mode, kwargs, default_model=model
    )
