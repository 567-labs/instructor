"""Compatibility names for the shared Chat Completions handlers."""

from instructor.v2.providers.openai.handlers import OpenAIJSONSchemaHandler as OpenRouterJSONSchemaHandler
from instructor.v2.providers.openai.handlers import (
    handle_openrouter_structured_outputs as handle_openrouter_structured_outputs,
)

__all__ = ["OpenRouterJSONSchemaHandler"]
