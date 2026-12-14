"""Core components of the instructor package."""

from typing import TYPE_CHECKING

from instructor import _export

from .exceptions import *  # noqa: F403
from .exceptions import __all__ as _errors
from .hooks import HookName, Hooks
from .patch import apatch, patch  # ty: ignore[deprecated]

if TYPE_CHECKING:
    from .client import AsyncInstructor, Instructor, Response, from_litellm, from_openai
    from .retry import retry_async, retry_sync

__all__ = ["Instructor", "AsyncInstructor", "Response"] + _errors + ["Hooks", "HookName", "patch", "apatch"]
__all__ += ["from_openai", "from_litellm", "retry_sync", "retry_async"]


def __getattr__(name: str):
    if name in ("client", "retry"):
        return _export(globals(), name, "." + name, module=True)
    module = ".retry" if name.startswith("retry_") else ".client"
    return _export(globals(), name, module if name in __all__ else None)
