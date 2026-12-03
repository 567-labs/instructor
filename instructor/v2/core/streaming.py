"""Request-local stream routing with legacy direct-handler compatibility."""

from __future__ import annotations

import inspect
from abc import abstractmethod
from instructor.v2.core.handler import ModeHandler
from collections.abc import AsyncIterator, Callable, Iterable
from functools import partial
from typing import Any, get_origin
from weakref import WeakKeyDictionary

from pydantic import BaseModel

from instructor.v2.core.json import (
    extract_json_from_stream,
    extract_json_from_stream_async,
)
from instructor.v2.dsl.iterable import IterableBase
from instructor.v2.dsl.parallel import ParallelBase
from instructor.v2.dsl.partial import PartialBase

_MISSING = object()


class StreamingModelState:
    """Share routing policy, without sharing provider event parsing.

    Core callers pass an explicit request-local boolean. The class-keyed marker
    exists only for legacy sequential prepare_request/parse_response calls that
    omit stream. Such calls cannot disambiguate overlapping identical models.
    """

    def __init__(self) -> None:
        self._streaming_models: WeakKeyDictionary[type[Any], None] = WeakKeyDictionary()

    def _prepare_tool_model(
        self, model: Any, kwargs: dict[str, Any]
    ) -> tuple[Any, bool]:
        # Streaming Iterable[T] collects items. Non-streaming Iterable[T] selects parallel tools.
        parallel = get_origin(model) is Iterable and not kwargs.get("stream")
        if not parallel:
            from instructor.v2.core.response_model import prepare_response_model

            model = prepare_response_model(model)
        self._register_streaming_from_kwargs(model, kwargs)
        return model, parallel

    def _register_streaming_from_kwargs(
        self, response_model: type[BaseModel] | None, kwargs: dict[str, Any]
    ) -> None:
        self.mark_streaming_model(response_model, bool(kwargs.get("stream")))

    def mark_streaming_model(
        self, response_model: type[BaseModel] | None, stream: bool
    ) -> None:
        if (
            stream
            and inspect.isclass(response_model)
            and issubclass(response_model, (IterableBase, PartialBase))
        ):
            self._streaming_models[response_model] = None

    def _consume_streaming_flag(
        self, response_model: type[BaseModel] | ParallelBase | None
    ) -> bool:
        # Single atomic pop avoids a check-then-delete race when two calls
        # consume the same marker concurrently.
        return (
            inspect.isclass(response_model)
            and self._streaming_models.pop(response_model, _MISSING) is not _MISSING
        )

    def _should_parse_streaming(
        self,
        response_model: type[BaseModel] | ParallelBase | None,
        stream: bool | None,
    ) -> bool:
        # Always retire the legacy marker, including when explicit True wins.
        registered = self._consume_streaming_flag(response_model)
        return bool(
            inspect.isclass(response_model)
            and issubclass(response_model, (IterableBase, PartialBase))
            and (registered if stream is None else stream)
        )


class StreamingResponseHandler(StreamingModelState, ModeHandler):
    """Dispatch request-local streams and finalize provider-parsed completions."""

    @abstractmethod
    def _parse_streaming_response(
        self,
        response_model: type[BaseModel],
        response: Any,
        validation_context: dict[str, Any] | None,
        strict: bool | None,
    ) -> Any: ...

    @abstractmethod
    def _parse_completion(
        self,
        response: Any,
        response_model: type[BaseModel],
        validation_context: dict[str, Any] | None,
        strict: bool | None,
    ) -> Any: ...

    def parse_response(
        self,
        response: Any,
        response_model: type[BaseModel],
        validation_context: dict[str, Any] | None = None,
        strict: bool | None = None,
        stream: bool | None = None,
        is_async: bool = False,  # noqa: ARG002
    ) -> Any:
        if self._should_parse_streaming(response_model, stream):
            return self._parse_streaming_response(
                response_model, response, validation_context, strict
            )
        parsed = self._parse_completion(
            response, response_model, validation_context, strict
        )
        return self._finalize_parsed_result(response_model, response, parsed)


class JSONPromptHandler(StreamingModelState):
    """Inject a schema prompt into chat messages without mutating the caller's list."""

    _markdown = True

    def prepare_request(
        self,
        response_model: type[BaseModel] | None,
        kwargs: dict[str, Any],
    ) -> tuple[type[BaseModel] | None, dict[str, Any]]:
        from instructor.v2.core.messages import json_prompt_messages

        self._register_streaming_from_kwargs(response_model, kwargs)
        if response_model is None:
            return None, kwargs
        prepared = kwargs.copy()
        if not self._markdown:
            prepared["response_format"] = {"type": "json_object"}
        prepared["messages"] = json_prompt_messages(
            kwargs.get("messages", []),
            response_model.model_json_schema(),
            markdown=self._markdown,
        )
        return response_model, prepared


def parse_model_stream(
    model: Any,
    response: Any,
    validation_context: dict[str, Any] | None,
    strict: bool | None,
    extract: Callable[..., Any],
    extract_async: Callable[..., Any],
    *,
    select_last_json: bool = False,
    lazy_partial: bool = False,
    parser_options: dict[str, Any] | None = None,
    task_lists: bool = False,
    **extract_options: Any,
) -> Any:
    """Route DSL streams for providers that collect synchronous partial snapshots."""
    asynchronous = isinstance(response, AsyncIterator)
    iterable = inspect.isclass(model) and issubclass(model, IterableBase)
    options = dict(parser_options or {})
    if validation_context is not None:
        options["context"] = validation_context
    if strict is not None:
        options["strict"] = strict
    if task_lists and iterable:
        options["task_parser"] = (
            model.tasks_from_task_list_chunks_async
            if asynchronous
            else model.tasks_from_task_list_chunks
        )

    raw = extract_async if asynchronous else extract
    if select_last_json and not iterable:
        select = (
            extract_json_from_stream_async if asynchronous else extract_json_from_stream
        )

        def extractor(events: Any) -> Any:
            return select(raw(events), single_model=True)
    else:
        extractor = partial(raw, **extract_options) if extract_options else raw

    if asynchronous:
        return model.from_streaming_response_async(
            response, stream_extractor=extractor, **options
        )
    results = model.from_streaming_response(
        response, stream_extractor=extractor, **options
    )
    return results if iterable or lazy_partial else list(results)
