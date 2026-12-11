"""Load only the requested batch backend."""

from importlib import import_module
from importlib.util import find_spec
from typing import TYPE_CHECKING

from .base import BatchProvider

_NAMES = {"openai": "OpenAIProvider", "anthropic": "AnthropicProvider", "mistral": "MistralProvider"}
__all__ = ["BatchProvider", *_NAMES.values(), "get_provider"]


def __getattr__(name: str) -> type[BatchProvider] | None:
    if name not in _NAMES.values():
        raise AttributeError(name)
    provider = name.removesuffix("Provider").lower()
    sdk = "mistralai" if provider == "mistral" else provider
    if find_spec(sdk) is None:
        return None
    return getattr(import_module("." + provider, __package__), name)


if TYPE_CHECKING:
    from .anthropic import AnthropicProvider as AnthropicProvider
    from .mistral import MistralProvider as MistralProvider
    from .openai import OpenAIProvider as OpenAIProvider
elif __spec__ is None:  # A standalone module namespace has no __getattr__ hook.
    globals().update({name: __getattr__(name) for name in _NAMES.values()})


def get_provider(provider_name: str) -> BatchProvider:
    if not (name := _NAMES.get(provider_name)):
        raise ValueError(f"Unsupported provider: {provider_name}")
    backend = globals()[name] if name in globals() else __getattr__(name)
    if backend is None:
        raise ValueError(f"{name.removesuffix('Provider')} is not installed. Install instructor[{provider_name}].")
    return backend()
