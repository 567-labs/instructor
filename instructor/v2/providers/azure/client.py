from instructor.v2.core.providers import Provider
from instructor.v2.providers.openai.client import _openai_factory

from_azure = _openai_factory(Provider.AZURE_OPENAI)
__all__ = ["from_azure"]
