"""SDK-independent types shared by client calls and provider factories."""

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Literal, Union

from typing_extensions import NotRequired, ReadOnly, TypedDict

from instructor import _optional as sdk

SyncRetry = Union[int, "sdk.tenacity.Retrying"]
AsyncRetry = Union[int, "sdk.tenacity.AsyncRetrying"]
Payload = dict[str, Any]
Context = Payload | None


class _Options(TypedDict, total=False):
    validation_context: Context
    validation_feedback: Literal["full", "compact"]
    cache_namespace: str
    cache_ttl: int | None
    autodetect_images: bool


if TYPE_CHECKING:
    from typing_extensions import TypeForm as TypeForm

    # PEP 728 lets SDK-specific keywords through while checking our own.
    class RequestOptions(_Options, extra_items=Any): ...

    class _OpenMessage(TypedDict, extra_items=ReadOnly[object]): ...
else:
    _OpenMessage = TypedDict
    TypeForm = type  # Keep annotations resolvable with typing-extensions 4.12.
    RequestOptions = _Options  # typing-extensions 4.12 predates extra_items.


class Message(_OpenMessage):
    """Read-only structural view shared by chat SDKs and ordinary message literals."""

    role: ReadOnly[Literal["user", "assistant", "system", "developer", "tool", "function", "model"]]
    content: ReadOnly[NotRequired[str | Iterable[object] | None]]
