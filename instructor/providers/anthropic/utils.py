"""Compatibility facade for ``instructor.providers.anthropic.utils``."""

from . import _helpers

__getattr__ = _helpers
