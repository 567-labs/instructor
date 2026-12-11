"""Typed, eager validation of parallel tool calls."""

from collections.abc import Generator, Iterable, Iterator
from typing import Any, Generic, TypeVar, get_args, get_origin

from pydantic import BaseModel
from pydantic_core import to_json
from typing_extensions import Self

from instructor.v2.core.errors import ResponseParsingError, malformed
from instructor.v2.core.messages import first_message
from instructor.v2.core.mode import Mode
from instructor.v2.core.protocols import Validation
from instructor.v2.core.utils import UNION_ORIGINS
from instructor.v2.core.wire_schema import wire_schema

T = TypeVar("T", bound=BaseModel)
_ToolInput = tuple[str, str | bytes]


def function_arguments(calls: Iterable[Any]) -> Iterator[_ToolInput]:
    """Normalize SDKs that return decoded argument objects alongside JSON strings."""
    for call in calls:
        args = call.function.arguments
        yield call.function.name, to_json(args) if isinstance(args, dict) else args


class ParallelBase(Generic[T]):
    def __init__(self, *models: type[T]):
        if not models:
            raise AssertionError("At least one model is required")
        self.models = models
        self.registry: dict[str, type[T]] = {}
        for model in models:
            name = self._get_model_name(model)
            if name in self.registry:
                raise ValueError(
                    f"Parallel response models must have unique tool names: {name!r} "
                    "is used by more than one model. Rename the models or their schema titles."
                )
            self.registry[name] = model

    @classmethod
    def _resolve(cls, typehint: object) -> Self:
        """Requests may already carry a prepared parallel registry."""
        return typehint if isinstance(typehint, cls) else cls(*get_types_array(typehint))

    def _get_model_name(self, model: type[T]) -> str:
        # OpenAI and Anthropic tool declarations use the JSON schema title.
        return wire_schema(model).get("title", model.__name__)

    def _calls(self, response: Any, mode: Mode, /) -> Iterable[_ToolInput]:
        message = first_message(response, "OpenAI", mode)
        if not (calls := getattr(message, "tool_calls", None)):
            label = mode.name if mode is Mode.PARALLEL_TOOLS else mode.value
            raise malformed(response, label, "No tool calls in response")
        return function_arguments(calls)

    def validate_calls(
        self, calls: Iterable[_ToolInput], response: Any, mode: Mode, context: Any, strict: bool | None
    ) -> list[T]:
        """Validate all calls before leaving the retry loop or exposing any result."""
        validate = Validation(context, strict)
        results = []
        for name, args in calls:
            model = model_for_tool_name(self.registry, name, mode=mode, raw_response=response)
            results.append(validate.json(model, args))
        return results

    def from_response(
        self, response: Any, mode: Mode, validation_context: Any = None, strict: bool | None = None
    ) -> Generator[T]:
        results = self.validate_calls(self._calls(response, mode), response, mode, validation_context, strict)
        return (result for result in results)


def is_union_type(typehint: object) -> bool:
    args = get_args(typehint)
    return bool(args) and get_origin(args[0]) in UNION_ORIGINS


def model_for_tool_name(
    registry: dict[str, type[T]], name: str, *, mode: Any = None, raw_response: Any = None
) -> type[T]:
    """Return the model for a tool name, or raise if the name was not registered."""
    if (model := registry.get(name)) is not None:
        return model
    reason = f"Unknown tool call {name!r}. Expected one of: {', '.join(sorted(registry))}."
    label = None if mode is None else str(getattr(mode, "value", mode))
    raise ResponseParsingError(reason, mode=label, raw_response=raw_response)


def get_types_array(typehint: object) -> tuple[type[Any], ...]:
    args = get_args(typehint)
    if get_origin(typehint) is not Iterable or len(args) != 1:
        raise TypeError(f"Model should be with Iterable instead of {typehint}")
    return get_args(args[0]) if get_origin(args[0]) in UNION_ORIGINS else args


def handle_parallel_model(typehint: type[Iterable[T]] | ParallelBase[T]) -> list[dict[str, Any]]:
    from instructor.v2.providers.openai.schema import function_tool

    return [function_tool(model) for model in ParallelModel(typehint).models]


def ParallelModel(typehint: type[Iterable[T]] | ParallelBase[T]) -> ParallelBase[T]:
    return ParallelBase._resolve(typehint)


class AnthropicParallelBase(ParallelBase[T]):
    def _calls(self, response: Any, _mode: Mode) -> Iterator[tuple[str, bytes]]:
        for block in getattr(response, "content", ()) or ():
            if getattr(block, "type", None) == "tool_use":
                yield block.name, to_json(block.input)


def AnthropicParallelModel(typehint: type[Iterable[T]]) -> AnthropicParallelBase[T]:
    return AnthropicParallelBase._resolve(typehint)


def handle_anthropic_parallel_model(typehint: object) -> list[dict[str, Any]]:
    from instructor.v2.providers.anthropic.schema import tool_schema

    return [tool_schema(model) for model in AnthropicParallelBase._resolve(typehint).models]


def google_calls(content: Any) -> Iterator[Any]:
    """Only named calls in the answer are eligible for validation or a reply."""
    for part in getattr(content, "parts", None) or ():
        call = getattr(part, "function_call", None)
        if getattr(call, "name", None) and not getattr(part, "thought", False):
            yield call


class VertexAIParallelBase(ParallelBase[T]):
    """Both Google backends declare function names from the Python class."""

    def _get_model_name(self, model: type[T]) -> str:
        return model.__name__

    def _calls(self, response: Any, mode: Mode) -> Iterable[_ToolInput]:
        candidates = getattr(response, "candidates", None) or ()
        if len(candidates) != 1 or not (calls := list(google_calls(getattr(candidates[0], "content", None)))):
            raise malformed(response, mode.name, "Expected one Google candidate with function calls")
        return ((call.name, to_json(call.args)) for call in calls)


def VertexAIParallelModel(typehint: type[Iterable[T]]) -> VertexAIParallelBase[T]:
    return VertexAIParallelBase._resolve(typehint)
