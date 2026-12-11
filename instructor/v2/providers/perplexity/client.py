from instructor.v2.core.providers import Provider
from instructor.v2.providers.openai.client import _openai_factory

from_perplexity = _openai_factory(Provider.PERPLEXITY)
__all__ = ["from_perplexity"]
