"""Decorator utilities for v2 mode registration."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import cache
from inspect import signature
from typing import TYPE_CHECKING, TypeVar

from instructor.v2.core.providers import Mode, Provider
from instructor.v2.core.registry import ModeHandlers, mode_registry

if TYPE_CHECKING:
    from instructor.v2.core.handler import ModeHandler

H = TypeVar("H", bound=type)


def _instantiate(cls: type, mode: Mode):
    try:
        sig = signature(cls)
    except (TypeError, ValueError):
        return cls(mode=mode)
    try:
        sig.bind(mode=mode)
    except TypeError:
        handler = cls()
        if hasattr(handler, "mode"):
            handler.mode = mode
        return handler
    # Never catch a TypeError from inside the constructor.
    return cls(mode=mode)


def register_mode_handler(provider: Provider | Iterable[Provider], mode: Mode | None = None) -> Callable[[H], H]:
    """Share one instance. Omit mode to use the handler's declared default."""

    def decorator(handler_class: H) -> H:
        handler = handler_class() if mode is None else _instantiate(handler_class, mode)
        selected = handler.mode if mode is None else mode
        callbacks = vars(ModeHandlers._bind(handler))
        for target_provider in (provider,) if isinstance(provider, Provider) else provider:
            mode_registry.register(provider=target_provider, mode=selected, **callbacks)
        return handler_class

    return decorator


M = TypeVar("M", bound="ModeHandler")


def _publish(*handlers: type[M]) -> tuple[dict[Mode, Callable[[], M]], list[str]]:
    """Declare built-ins without registering other providers. Gateways share one instance per mode."""
    return {Mode(getattr(cls, "mode", None)): cache(cls) for cls in handlers}, [cls.__name__ for cls in handlers]
