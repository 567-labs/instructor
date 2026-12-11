from instructor.v2.core.providers import Provider
from instructor.v2.providers.openai.client import _openai_factory

from_openrouter = _openai_factory(Provider.OPENROUTER)
__all__ = ["from_openrouter"]
