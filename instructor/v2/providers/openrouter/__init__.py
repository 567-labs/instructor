from typing import TYPE_CHECKING

from instructor import _public

if TYPE_CHECKING:
    from .client import from_openrouter as from_openrouter
    from .handlers import OpenRouterJSONSchemaHandler as OpenRouterJSONSchemaHandler

__all__, __getattr__ = _public(globals(), (".handlers", "OpenRouterJSONSchemaHandler"), (".client", "from_openrouter"))
