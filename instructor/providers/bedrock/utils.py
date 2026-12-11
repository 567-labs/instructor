"""Compatibility facade for ``instructor.providers.bedrock.utils``."""

from . import _helpers

__getattr__ = _helpers
