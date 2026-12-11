"""Compatibility exports. Resolve optional provider helpers only on demand."""

from typing import TYPE_CHECKING

from instructor import _public

from .core import __all__ as _core

if TYPE_CHECKING:
    from .core import *  # noqa: F403
    from .providers import Provider as Provider
    from .providers import get_provider as get_provider

__all__, __getattr__ = _public(
    globals(),
    (".core", *_core),
    (".providers", "Provider", "get_provider"),
    ("..v2.providers.gemini.utils", "transform_to_gemini_prompt", "verify_no_unions", "map_to_gemini_function_schema"),
    ("..v2.providers.genai.request", "update_genai_kwargs"),
    ("..v2.providers.gemini.utils", "update_gemini_kwargs", "extract_genai_system_message"),
    ("..v2.providers.gemini.utils", "convert_to_genai_messages"),
    ("..v2.providers.claude", "SystemMessage", "combine_system_messages", "extract_system_messages"),
)
