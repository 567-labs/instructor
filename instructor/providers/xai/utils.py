"""Compatibility facade for ``instructor.providers.xai.utils``."""

from . import _helpers

__getattr__ = _helpers
