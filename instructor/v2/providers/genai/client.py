from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, overload

from instructor.v2.core.client import AsyncInstructor, Instructor
from instructor.v2.core.errors import ClientError
from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from ...core.patch import patch_v2
from ...core.registry import require_mode

# Ensure handlers are registered (decorators auto-register on import)
from . import handlers  # noqa: F401

if TYPE_CHECKING:
    from google.genai import Client
else:
    try:
        from google.genai import Client
    except ImportError:
        Client = None  # type: ignore[assignment]


@overload
def from_genai(
    client: Client,
    mode: Mode = Mode.TOOLS,
    *,
    use_async: Literal[True],
    **kwargs: Any,
) -> AsyncInstructor: ...


@overload
def from_genai(
    client: Client,
    mode: Mode = Mode.TOOLS,
    *,
    use_async: Literal[False] = False,
    **kwargs: Any,
) -> Instructor: ...


def from_genai(
    client: Client,
    mode: Mode = Mode.TOOLS,
    *,
    use_async: bool = False,
    model: str | None = None,
    **kwargs: Any,
) -> Instructor | AsyncInstructor:
    """
    Create a v2 Instructor client from a google.genai.Client instance.

    Supports generic modes (TOOLS, JSON).

    Args:
        client: google.genai.Client instance
        mode: Mode to use (defaults to Mode.TOOLS)
        use_async: Whether to use async client
        model: Default model name to inject into requests if not provided
        **kwargs: Additional kwargs passed to Instructor constructor
    """
    if Client is None:
        raise ClientError(
            "google-genai is not installed. Install it with: pip install google-genai"
        )

    if not isinstance(client, Client):
        raise ClientError(
            f"Client must be an instance of google.genai.Client. Got: {type(client).__name__}"
        )

    normalized_mode = require_mode(Provider.GENAI, mode)

    def generate(models: Any, call_kwargs: dict[str, Any]) -> Any:
        model_name = call_kwargs.pop("model", None) or model or ""
        method = (
            models.generate_content_stream
            if call_kwargs.pop("stream", False)
            else models.generate_content
        )
        return method(model=model_name, **call_kwargs)

    if use_async:

        async def async_wrapper(*_args: Any, **call_kwargs: Any) -> Any:
            return await generate(client.aio.models, call_kwargs)

        create = async_wrapper
        wrapper = AsyncInstructor
    else:

        def sync_wrapper(*_args: Any, **call_kwargs: Any) -> Any:
            return generate(client.models, call_kwargs)

        create = sync_wrapper
        wrapper = Instructor

    return wrapper._from_sdk(
        patch_v2,
        client,
        create,
        Provider.GENAI,
        normalized_mode,
        kwargs,
        default_model=model,
    )
