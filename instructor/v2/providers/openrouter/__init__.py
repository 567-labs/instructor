from instructor.v2.providers import TYPE_CHECKING, _exports

if TYPE_CHECKING:
    from .client import from_openrouter
    from .handlers import OpenRouterJSONSchemaHandler

__all__ = ["OpenRouterJSONSchemaHandler", "from_openrouter"]
__getattr__ = _exports(globals())
