"""Callable interfaces for independent stages of a provider request."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Generator, Iterable
from typing import Any, NamedTuple, Protocol, TypeVar

from pydantic import BaseModel
from pydantic_core import to_json
from typing_extensions import TypedDict

from instructor._types import AsyncRetry as AsyncRetry
from instructor._types import Context as Context
from instructor._types import Payload as Payload
from instructor._types import RequestOptions as RequestOptions
from instructor._types import SyncRetry as SyncRetry
from instructor._types import TypeForm as TypeForm
from instructor.v2.core.providers import Mode, Provider

Model = type[BaseModel]
Request = tuple[Model | None, Payload]

T = TypeVar("T", bound=BaseModel)
RequestModel = TypeVar("RequestModel")


class _ParseOptions(TypedDict, total=False):
    validation_context: Context
    strict: bool | None
    mode: Mode
    provider: Provider


class Validation(NamedTuple):
    """Apply the same JSON validation rules to text and SDK-decoded values."""

    context: Context
    strict: bool | None
    tool_name: str | None = None
    require_name: bool = False

    def tool_options(self) -> Payload:
        # Keep older single-tool callbacks callable without new keywords.
        return {"require_name": True} if self.require_name else {}

    def json(self, model: type[T], value: str | bytes) -> T:
        return model.model_validate_json(value, context=self.context, strict=self.strict)

    def decoded(self, model: type[T], value: object) -> T:
        """SDKs may decode JSON first. Preserve JSON validation for dates, UUIDs and tuples."""
        return self.json(model, to_json(value))


class RequestHandler(Protocol):
    """Prepares request kwargs for a specific mode."""

    def __call__(
        self, response_model: TypeForm[RequestModel] | None, kwargs: Payload
    ) -> tuple[type[RequestModel] | None, Payload]: ...


class ReaskHandler(Protocol):
    """Handles validation failures and prepares retry requests."""

    def __call__(self, kwargs: Payload, response: Any, exception: Exception) -> Payload: ...


class ResponseParser(Protocol):
    """Parses API response into validated Pydantic model."""

    def __call__(
        self,
        response: Any,
        response_model: type[T],
        validation_context: Context = None,
        strict: bool | None = None,
        stream: bool = False,
        is_async: bool = False,
    ) -> T: ...


def parse(
    parser: ResponseParser,
    raw: Any,
    model: type[T],
    context: Context,
    strict: bool | None,
    stream: bool = False,
    asynchronous: bool = False,
) -> T:
    """Use keyword arguments even for extension parsers with keyword-only signatures."""
    return parser(
        response=raw,
        response_model=model,
        validation_context=context,
        strict=strict,
        stream=stream,
        is_async=asynchronous,
    )


class StreamExtractor(Protocol):
    """Extract JSON chunks from a streaming response."""

    def __call__(self, completion: Iterable[Any]) -> Generator[str]: ...


class AsyncStreamExtractor(Protocol):
    """Extract JSON chunks from an async streaming response."""

    def __call__(self, completion: AsyncGenerator[Any]) -> AsyncGenerator[str]: ...


class MessageConverter(Protocol):
    """Convert multimodal messages to provider-specific formats."""

    def __call__(self, messages: list[Payload], autodetect_images: bool = False) -> list[Payload]: ...


class TemplateHandler(Protocol):
    """Apply template context to provider-specific message formats."""

    def __call__(self, kwargs: Payload, context: Context) -> Payload: ...
