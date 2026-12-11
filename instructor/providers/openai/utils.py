"""Compatibility facade for ``instructor.providers.openai.utils``."""

from . import _helpers

__getattr__ = _helpers
