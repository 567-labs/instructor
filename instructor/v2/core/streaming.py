"""Request-local stream routing with legacy direct-handler compatibility."""

from __future__ import annotations

import inspect
from abc import abstractmethod
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Generator, Iterable
from contextlib import contextmanager, suppress
from functools import partial
from typing import Any, NamedTuple, TypeGuard, get_origin
from weakref import WeakKeyDictionary

from typing_extensions import TypeIs

from instructor.v2.core.errors import ConfigurationError, IncompleteOutputException
from instructor.v2.core.handler import Context, ModeHandler, Model, Payload, Request
from instructor.v2.core.json import extract_json_from_stream, extract_json_from_stream_async
from instructor.v2.core.messages import with_instruction
from instructor.v2.core.mode import Mode
from instructor.v2.core.response_model import _ensure_schema
from instructor.v2.core.wire_schema import schema_instruction
from instructor.v2.dsl._stream import AsyncExtractor, Extract, Extractor
from instructor.v2.dsl.iterable import IterableBase
from instructor.v2.dsl.parallel import ParallelBase
from instructor.v2.dsl.partial import PartialBase


def supports_stream(model: object) -> TypeIs[type[IterableBase | PartialBase]]:
    return isinstance(model, type) and issubclass(model, (IterableBase, PartialBase))


class StreamingModelState:
    """Share routing policy, without sharing provider event parsing.

    Core callers pass an explicit request-local boolean. The class-keyed marker
    exists only for legacy sequential prepare_request/parse_response calls that
    omit stream. Such calls cannot disambiguate overlapping identical models.
    """

    def __init__(self) -> None:
        self._streaming_models: WeakKeyDictionary[type[Any], None] = WeakKeyDictionary()

    @staticmethod
    def _parallel(model: object) -> bool:
        return not isinstance(model, type) and get_origin(model) is Iterable

    def _prepare_tool_model(self, model: Any, kwargs: Payload, explicit: bool = False) -> tuple[Any, bool]:
        stream = bool(kwargs.get("stream"))
        if explicit and stream:
            raise ConfigurationError("stream=True is not supported when using PARALLEL_TOOLS mode")
        if explicit or (not stream and self._parallel(model)):
            return model, True
        model = _ensure_schema(model)
        if stream:
            self.mark_streaming_model(model, True)
        return model, False

    def _register_streaming_from_kwargs(self, response_model: Model | None, kwargs: Payload) -> None:
        self.mark_streaming_model(response_model, bool(kwargs.get("stream")))

    def mark_streaming_model(self, response_model: Model | None, stream: bool) -> None:
        if stream and supports_stream(response_model):
            self._streaming_models[response_model] = None

    def _consume_streaming_flag(self, response_model: Model | ParallelBase | None) -> bool:
        return isinstance(response_model, type) and self._streaming_models.pop(response_model, False) is None

    def _should_parse_streaming(
        self, response_model: Model | ParallelBase | None, stream: bool | None
    ) -> TypeGuard[Model]:
        # Retire even an overridden marker in a single pop.
        marked = bool(self._streaming_models) and self._consume_streaming_flag(response_model)
        return (marked if stream is None else stream) and supports_stream(response_model)


class StreamPlan(NamedTuple):
    extract: Extractor[Iterable[Any]] | AsyncExtractor[AsyncIterable[Any]]
    task_lists: bool = False
    lazy: bool = False
    mode: Mode | None = None


_DSL_PARSERS = (Extract.from_streaming_response.__func__, Extract.from_streaming_response_async.__func__)


class ModelStream:
    @abstractmethod
    def _stream_plan(self, model: Model, many: bool, asynchronous: bool) -> StreamPlan: ...

    def _parse_streaming_response(
        self,
        response_model: Model,
        response: Any,
        validation_context: Context,
        strict: bool | None,
        *,
        lazy_partial: bool = False,
    ) -> Any:
        model: Any = response_model
        many = issubclass(model, IterableBase)
        asynchronous = isinstance(response, AsyncIterable)
        plan = self._stream_plan(model, many, asynchronous)
        parse = model.from_streaming_response_async if asynchronous else model.from_streaming_response
        options: Payload = {}
        if validation_context is not None:
            options["context"] = validation_context
        if strict is not None:
            options["strict"] = strict
        if plan.task_lists and many:
            options["task_parser"] = (
                model.tasks_from_task_list_chunks_async if asynchronous else model.tasks_from_task_list_chunks
            )
        if plan.mode is not None and getattr(parse, "__func__", None) not in _DSL_PARSERS:
            with suppress(ValueError, TypeError):  # Extension methods may lack a signature.
                if "mode" in inspect.signature(parse).parameters:
                    options["mode"] = plan.mode
        result = parse(response, stream_extractor=plan.extract, **options)
        return result if asynchronous or many or lazy_partial or plan.lazy else list(result)


class StreamingResponseHandler(ModelStream, StreamingModelState, ModeHandler):
    """Dispatch request-local streams and finalize provider-parsed completions."""

    _bare_streams = False
    _unwrap = True

    @staticmethod
    def _truncated(_event: Any, /) -> bool:
        """Native adapters override this for both samples and streams. Chat checks the selected choice."""
        return False

    @abstractmethod
    def _parse_completion(self, response: Any, model: Any, context: Context, strict: bool | None, /) -> Any: ...

    def parse_response(
        self,
        response: Any,
        response_model: Model | ParallelBase | None,
        validation_context: Context = None,
        strict: bool | None = None,
        stream: bool | None = None,
        is_async: bool = False,  # noqa: ARG002 - Use the protocol of the source stream.
    ) -> Any:
        if response_model is None:
            return response
        # Writer uses the old prepare/parse marker only for a bare stream.
        if not stream and self._bare_streams:
            stream = False if hasattr(response, "choices") else None
        if self._should_parse_streaming(response_model, stream):
            return self._parse_streaming_response(response_model, response, validation_context, strict)
        if self._truncated(response):
            raise IncompleteOutputException(last_completion=response)
        parsed = self._parse_completion(response, response_model, validation_context, strict)
        return self._finalize_parsed_result(response_model, response, parsed) if self._unwrap else parsed


class JSONPromptHandler(StreamingModelState):
    """Inject a schema prompt into chat messages without mutating the caller's list."""

    _markdown = True
    _merge_messages = True

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        self._register_streaming_from_kwargs(response_model, kwargs)
        if response_model is None:
            return None, kwargs
        prepared = kwargs.copy()
        if not self._markdown:
            prepared["response_format"] = {"type": "json_object"}
        prepared["messages"] = with_instruction(
            kwargs.get("messages", []),
            schema_instruction(response_model),
            markdown=self._markdown,
            merge=self._merge_messages,
        )
        return response_model, prepared


class TextStream(StreamingResponseHandler):
    """Decode one text fragment per SDK event using per-stream limit state."""

    @abstractmethod
    def _extract_chunk_json(self, chunk: Any) -> str | None: ...

    @contextmanager
    def _decoder(self, require_complete: bool) -> Generator[Callable[[Any], str | None]]:
        last = None

        def read(chunk: Any) -> str | None:
            nonlocal last
            try:
                if require_complete and self._truncated(chunk):
                    last = chunk
                return self._extract_chunk_json(chunk)
            except (AttributeError, IndexError):
                return None  # Empty candidates and metadata-only events.

        yield read
        if last is not None:
            raise IncompleteOutputException(last_completion=last)

    _task_lists = False
    _lazy = False
    _markdown = False

    def _stream_plan(self, model: Model, many: bool, asynchronous: bool) -> StreamPlan:  # noqa: ARG002
        if self._markdown and not many:
            if asynchronous:
                return StreamPlan(
                    lambda events: extract_json_from_stream_async(
                        self.extract_streaming_json_async(events), single_model=True
                    )
                )
            return StreamPlan(
                lambda events: extract_json_from_stream(self.extract_streaming_json(events), single_model=True)
            )
        read = self.extract_streaming_json_async if asynchronous else self.extract_streaming_json
        return StreamPlan(partial(read, require_complete=many), task_lists=self._task_lists, lazy=self._lazy)

    def extract_streaming_json(self, completion: Iterable[Any], *, require_complete: bool = False) -> Generator[str]:
        with self._decoder(require_complete) as read:
            for chunk in completion:
                if (text := read(chunk)) is not None:
                    yield text

    async def extract_streaming_json_async(
        self, completion: AsyncIterable[Any], *, require_complete: bool = False
    ) -> AsyncGenerator[str]:
        with self._decoder(require_complete) as read:
            async for chunk in completion:
                if (text := read(chunk)) is not None:
                    yield text
