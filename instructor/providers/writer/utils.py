"""Compatibility facade for ``instructor.providers.writer.utils``."""

from . import _helpers

__getattr__ = _helpers
