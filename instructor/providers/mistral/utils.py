"""Compatibility facade for ``instructor.providers.mistral.utils``."""

from . import _helpers

__getattr__ = _helpers
