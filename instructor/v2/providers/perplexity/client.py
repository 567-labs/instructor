from instructor.v2.core.providers import Mode, Provider
from instructor.v2.providers.openai.client import _openai_factory

from_perplexity = _openai_factory(Provider.PERPLEXITY, Mode.MD_JSON)
__all__ = ["from_perplexity"]
