from instructor.v2.providers import TYPE_CHECKING, _exports

if TYPE_CHECKING:
    from .client import from_perplexity
    from .handlers import PerplexityMDJSONHandler

__all__ = ["PerplexityMDJSONHandler", "from_perplexity"]
__getattr__ = _exports(globals())
