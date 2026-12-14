"""SDK-independent types shared by client calls and provider factories."""

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Literal, Union

from typing_extensions import NotRequired, ReadOnly, TypedDict

from instructor import _optional as sdk

SyncRetry = Union[int, "sdk.tenacity.Retrying"]
AsyncRetry = Union[int, "sdk.tenacity.AsyncRetrying"]
Payload = dict[str, Any]
Context = Payload | None


if TYPE_CHECKING:
    from typing_extensions import TypeForm as TypeForm

    # PEP 728 lets SDK-specific keywords through while checking our own.
    class _OpenOptions(TypedDict, extra_items=Any): ...

    class _OpenMessage(TypedDict, extra_items=ReadOnly[object]): ...
else:
    _OpenMessage = _OpenOptions = TypedDict
    TypeForm = type  # Keep annotations resolvable with typing-extensions 4.12.


class _Extras(_OpenOptions, total=False):
    validation_context: Context
    validation_feedback: Literal["full", "compact"]
    cache_namespace: str
    cache_ttl: int | None
    autodetect_images: bool


class _BudgetOptions(_Extras, total=False):
    token_budget: int | None


class RequestOptions(_BudgetOptions, total=False):
    """Client defaults. Methods with explicit parameters unpack only the remaining options."""

    context: Context
    strict: bool


class Message(_OpenMessage):
    """Read-only structural view shared by chat SDKs and ordinary message literals."""

    role: ReadOnly[Literal["user", "assistant", "system", "developer", "tool", "function", "model"]]
    content: ReadOnly[NotRequired[str | Iterable[object] | None]]
