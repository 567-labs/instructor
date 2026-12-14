"""Compatibility helpers for legacy provider import paths."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import partial
from importlib import import_module
from typing import Any


def resolve_provider_attr(provider: str, modules: Iterable[str], name: str) -> Any:
    """Resolve a legacy provider attribute from the v2 provider package."""
    # Import machinery probes ordinary modules for package paths.
    if name == "__path__":
        raise AttributeError(name)
    for module_name in modules:
        module = import_module(f"instructor.v2.providers.{provider}.{module_name}")
        try:
            return getattr(module, name)
        except AttributeError:
            continue
    raise AttributeError(f"module 'instructor.providers.{provider}' has no attribute {name!r}")


def make_getattr(provider: str, modules: Iterable[str]) -> Callable[[str], Any]:
    return partial(resolve_provider_attr, provider, tuple(modules))


def legacy_paths(provider: str, *helpers: str):
    """Give the package its client first. The utils module sees only helper symbols."""
    return make_getattr(provider, ("client", *helpers)), make_getattr(provider, helpers)
