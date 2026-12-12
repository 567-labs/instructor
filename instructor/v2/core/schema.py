"""Compatibility exports for provider-owned schema generation."""

from instructor.v2.providers.anthropic.schema import generate_anthropic_schema
from instructor.v2.providers.gemini.schema import generate_gemini_schema
from instructor.v2.providers.openai.schema import generate_openai_schema, make_strict_schema

__all__ = ["generate_openai_schema", "generate_anthropic_schema", "generate_gemini_schema", "make_strict_schema"]
