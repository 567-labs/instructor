"""Compatibility facade for ``instructor.providers.cohere.utils``."""

from . import _helpers

__getattr__ = _helpers
