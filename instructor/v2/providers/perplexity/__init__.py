from typing import TYPE_CHECKING

from instructor import _public

if TYPE_CHECKING:
    from .client import from_perplexity as from_perplexity
    from .handlers import PerplexityMDJSONHandler as PerplexityMDJSONHandler

__all__, __getattr__ = _public(globals(), (".handlers", "PerplexityMDJSONHandler"), (".client", "from_perplexity"))
