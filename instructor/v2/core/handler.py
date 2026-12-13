"""Base handler class for v2 mode handlers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel

from instructor.v2.dsl.iterable import IterableBase
from instructor.v2.dsl.parallel import ParallelBase
from instructor.v2.dsl.response_list import ListResponse
from instructor.v2.dsl.simple_type import unwrap_adapter

from .protocols import Context, Model, Payload, Request, Validation


class ModeHandler(ABC):
    """Base interface for request preparation, correction and response parsing."""

    supports_schema_strict: bool = False

    @abstractmethod
    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request: ...

    @abstractmethod
    def handle_reask(self, kwargs: Payload, response: Any, exception: Exception) -> Payload: ...

    @abstractmethod
    def parse_response(
        self,
        response: Any,
        response_model: Model,
        validation_context: Context = None,
        strict: bool | None = None,
        stream: bool = False,
        is_async: bool = False,
    ) -> BaseModel: ...

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}>"

    @staticmethod
    def _finalize_parsed_result(response_model: Model | ParallelBase, response: Any, parsed: Any) -> Any:
        return _finish(parsed, response, wrapped=False, parallel=isinstance(response_model, ParallelBase))


class CorrectionHandler(ABC):
    """Expose the selected correction through the public instance method."""

    @staticmethod
    @abstractmethod
    def _reask(kwargs: Payload, response: Any, exception: Exception) -> Payload: ...

    def handle_reask(self, kwargs: Payload, response: Any, exception: Exception) -> Payload:
        return self._reask(kwargs, response, exception)


class CompletionHandler(ModeHandler):
    """Use one validation policy for direct calls and retry attempts."""

    @abstractmethod
    def _decode(
        self, response: Any, model: Any, validate: Validation, stream: bool | None, *, direct: bool = False
    ) -> Any: ...

    def parse_response(
        self,
        response: Any,
        response_model: Model | ParallelBase | None,
        validation_context: Context = None,
        strict: bool | None = None,
        stream: bool | None = None,
        is_async: bool = False,  # noqa: ARG002 - Use the protocol of the source stream.
        *,
        tool_name: str | None = None,
    ) -> Any:
        if response_model is None:
            return response
        return self._decode(
            response, response_model, Validation(validation_context, strict, tool_name), stream, direct=True
        )


def _finish(parsed: Any, raw: Any, usage: Any = None, *, wrapped: bool = True, parallel: bool = False) -> Any:
    """Unwrap DSL containers and preserve lazy iterators at every provider boundary."""
    if IterableBase in type(parsed).__mro__:
        items = map(unwrap_adapter, parsed.tasks)
        return ListResponse(items, raw, usage) if wrapped else list(items)
    return _attach_metadata(parsed if parallel else unwrap_adapter(parsed), raw, usage, wrapped)


def _attach_metadata(value: Any, raw: Any, usage: Any, wrapped: bool) -> Any:
    match value:
        case list() if wrapped:
            if ListResponse not in type(value).__mro__:
                return ListResponse(value, raw, usage)
        case _ if BaseModel not in type(value).__mro__:
            return value
    object.__setattr__(value, "_raw_response", raw)
    if usage is not None or "_total_usage" in value.__dict__:
        object.__setattr__(value, "_total_usage", usage)
    return value
