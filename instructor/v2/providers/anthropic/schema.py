"""Anthropic-specific schema helpers."""

from __future__ import annotations

import functools

from pydantic import BaseModel

from instructor.v2.core.wire_schema import Schema, tool_metadata, wire_schema


@functools.lru_cache(maxsize=256)
def generate_anthropic_schema(model: type[BaseModel]) -> Schema:
    """Generate an Anthropic tool schema from a Pydantic model."""
    schema = model.model_json_schema()
    return {**tool_metadata(model, schema), "input_schema": schema}


def tool_schema(model: type[BaseModel]) -> Schema:
    return wire_schema(model, generate_anthropic_schema.__wrapped__)
