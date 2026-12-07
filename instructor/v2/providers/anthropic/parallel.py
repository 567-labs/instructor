"""Anthropic-specific parallel response helpers."""

from __future__ import annotations

import json
from collections.abc import Generator, Iterable
from typing import Any, TypeVar, cast, overload

from pydantic import BaseModel

from instructor.v2.core.function_calls import ResponseSchema, openai_schema
from instructor.v2.core.mode import Mode
from instructor.v2.dsl.parallel import (
    ParallelBase,
    get_types_array,
    model_for_tool_name,
    raise_if_no_tool_calls,
)

T = TypeVar("T", bound=BaseModel)


def handle_parallel_model(typehint: object) -> list[dict[str, Any]]:
    """Build Anthropic tool schemas for a parallel model."""
    return [
        cast(type[ResponseSchema], openai_schema(model)).anthropic_schema
        for model in AnthropicParallelModel(typehint).models
    ]


class AnthropicParallelBase(ParallelBase[T]):
    def from_response(
        self,
        response: Any,
        mode: Mode,
        validation_context: Any | None = None,
        strict: bool | None = None,
    ) -> Generator[T, None, None]:
        results: list[T] = []
        for content in getattr(response, "content", None) or []:
            if getattr(content, "type", None) == "tool_use":
                name = content.name
                arguments = content.input
                model = model_for_tool_name(
                    self.registry, name, mode=mode, raw_response=response
                )
                json_str = json.dumps(arguments)
                results.append(
                    model.model_validate_json(
                        json_str, context=validation_context, strict=strict
                    )
                )
        raise_if_no_tool_calls(results, mode=mode, raw_response=response)
        return (result for result in results)


@overload
def AnthropicParallelModel(typehint: type[Iterable[T]]) -> AnthropicParallelBase[T]: ...


@overload
def AnthropicParallelModel(typehint: object) -> AnthropicParallelBase[Any]: ...


def AnthropicParallelModel(typehint: object) -> AnthropicParallelBase[Any]:
    return AnthropicParallelBase(*get_types_array(typehint))
