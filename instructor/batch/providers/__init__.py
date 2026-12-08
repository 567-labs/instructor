"""
Provider-specific batch processing implementations.

This module contains provider-specific implementations for OpenAI, Anthropic,
Mistral and Google batch processing APIs.
"""

from .base import BatchProvider
import importlib.util

if importlib.util.find_spec("openai") is not None:
    from .openai import OpenAIProvider
else:
    OpenAIProvider = None
if importlib.util.find_spec("anthropic") is not None:
    from .anthropic import AnthropicProvider
else:
    AnthropicProvider = None
if importlib.util.find_spec("mistralai") is not None:
    from .mistral import MistralProvider
else:
    MistralProvider = None


def _has_google_genai() -> bool:
    # find_spec imports the parent package, which raises when "google" is absent
    try:
        return importlib.util.find_spec("google.genai") is not None
    except ModuleNotFoundError:
        return False


if _has_google_genai():
    from .google import GoogleProvider
else:
    GoogleProvider = None


def get_provider(provider_name: str) -> BatchProvider:
    """Factory function to get the appropriate provider instance"""
    if provider_name == "openai":
        if OpenAIProvider is None:
            raise ValueError("OpenAI is not installed")
        return OpenAIProvider()
    if provider_name == "anthropic":
        if AnthropicProvider is None:
            raise ValueError("Anthropic is not installed")
        return AnthropicProvider()
    if provider_name == "mistral":
        if MistralProvider is None:
            raise ValueError("Mistral is not installed")
        return MistralProvider()
    if provider_name == "google":
        if GoogleProvider is None:
            raise ValueError(
                'google-genai is not installed. Install it with pip install "instructor[google-genai]"'
            )
        return GoogleProvider()
    raise ValueError(f"Unsupported provider: {provider_name}")


__all__ = [
    "BatchProvider",
    "OpenAIProvider",
    "AnthropicProvider",
    "MistralProvider",
    "GoogleProvider",
    "get_provider",
]
