from instructor.v2.providers import TYPE_CHECKING, _exports

if TYPE_CHECKING:
    from .client import from_vertexai
    from .handlers import VertexAIJSONHandler, VertexAIParallelToolsHandler, VertexAIToolsHandler

__all__ = ["VertexAIJSONHandler", "VertexAIParallelToolsHandler", "VertexAIToolsHandler", "from_vertexai"]
__getattr__ = _exports(globals())
