"""Request-local stream routing with legacy direct-handler compatibility."""

from __future__ import annotations

import inspect
from abc import abstractmethod
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Generator, Iterable
from contextlib import suppress
from functools import partial
from typing import Any, NamedTuple, TypedDict, TypeGuard, get_origin
from weakref import WeakKeyDictionary

from typing_extensions import TypeIs, Unpack

from instructor.v2.core.errors import ConfigurationError, IncompleteOutputException
from instructor.v2.core.handler import CompletionHandler, Context, ModeHandler, Model, Payload, Request
from instructor.v2.core.json import _FencedRecord, extract_json_from_stream, extract_json_from_stream_async
from instructor.v2.core.messages import with_instruction
from instructor.v2.core.mode import Mode
from instructor.v2.core.protocols import Validation
from instructor.v2.core.response_model import _ensure_schema
from instructor.v2.core.tools import ToolSlots
from instructor.v2.core.wire_schema import schema_instruction
from instructor.v2.dsl._stream import AsyncExtractor, Decoder, Extract, Extractor, decode, decode_async
from instructor.v2.dsl.iterable import IterableBase
from instructor.v2.dsl.parallel import ParallelBase
from instructor.v2.dsl.partial import PartialBase


def supports_stream(model: object) -> TypeIs[type[IterableBase | PartialBase]]:
    return isinstance(model, type) and issubclass(model, (IterableBase, PartialBase))


class StreamingModelState:
    """Consume one model marker when a legacy handler call omits `stream`.

    Overlapping calls for the same model require the request's explicit flag.
    """

    def __init__(self) -> None:
        self._streaming_models: WeakKeyDictionary[type[Any], None] = WeakKeyDictionary()

    @staticmethod
    def _parallel(model: object) -> bool:
        # Plain classes have no typing origin. On Python 3.10, isinstance(alias, type)
        # also matches Iterable[T], so inspect its actual metaclass here.
        return not issubclass(type(model), type) and get_origin(model) is Iterable

    def _prepare_tool_model(self, model: Any, kwargs: Payload, explicit: bool = False) -> tuple[Any, bool]:
        stream = bool(kwargs.get("stream"))
        if explicit and stream:
            raise ConfigurationError("stream=True is not supported when using PARALLEL_TOOLS mode")
        if explicit or (not stream and self._parallel(model)):
            return model, True
        model = _ensure_schema(model)
        self.mark_streaming_model(model, stream)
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


class _StreamOptions(TypedDict, total=False):
    single_model: bool
    require_complete: bool
    _group_candidates: bool
    require_name: bool


def _slots(name: str | None, single: bool, options: _StreamOptions) -> ToolSlots | None:
    return ToolSlots(name, single, require_name=options.get("require_name", False)) if name else None


StreamDecoder = Decoder[Any, str]


class StreamPlan(NamedTuple):
    extract: Extractor[Iterable[Any]] | AsyncExtractor[AsyncIterable[Any]]
    lazy: bool = False
    mode: Mode | None = None


_DSL_PARSERS = (Extract.from_streaming_response.__func__, Extract.from_streaming_response_async.__func__)


class StreamingResponseHandler(StreamingModelState, CompletionHandler):
    """Dispatch request-local streams and finalize provider-parsed completions."""

    _implicit_stream: Callable[[Any], bool | None] | None = None
    _lazy = False
    _unwrap = True

    @abstractmethod
    def _stream_plan(
        self, model: Model, many: bool, asynchronous: bool, tool_name: str | None = None, **options: Any
    ) -> StreamPlan: ...

    def _parse_streaming_response(
        self,
        response_model: Model,
        response: Any,
        validation_context: Context,
        strict: bool | None,
        *,
        lazy_partial: bool = False,
        tool_name: str | None = None,
        **selection: Unpack[_StreamOptions],
    ) -> Any:
        model: Any = response_model
        many = issubclass(model, IterableBase)
        asynchronous = isinstance(response, AsyncIterable)
        plan = self._stream_plan(model, many, asynchronous, tool_name, **selection)
        parse = model.from_streaming_response_async if asynchronous else model.from_streaming_response
        options: Payload = {k: v for k, v in (("context", validation_context), ("strict", strict)) if v is not None}
        if plan.mode is not None and getattr(parse, "__func__", None) not in _DSL_PARSERS:
            with suppress(ValueError, TypeError):  # Extension methods may lack a signature.
                if "mode" in inspect.signature(parse).parameters:
                    options["mode"] = plan.mode
        result = parse(response, stream_extractor=plan.extract, **options)
        return result if any((asynchronous, many, lazy_partial, plan.lazy)) else list(result)

    @staticmethod
    def _truncated(_event: Any, /) -> bool:
        """Native adapters override this for both samples and streams. Chat checks the selected choice."""
        return False

    @abstractmethod
    def _parse_completion(self, response: Any, model: Any, validate: Validation, /) -> Any: ...

    def _decode(
        self,
        response: Any,
        model: Model | ParallelBase,
        validate: Validation,
        stream: bool | None,
        *,
        direct: bool = False,
    ) -> Any:
        """Leave wrapping to the retry loop unless a direct call or provider owns it."""
        if not stream and self._implicit_stream:
            stream = self._implicit_stream(response)
        if self._should_parse_streaming(model, stream):
            lazy = self._lazy and stream is True
            return self._parse_streaming_response(
                model,
                response,
                validate.context,
                validate.strict,
                lazy_partial=lazy,
                tool_name=validate.tool_name,
                **validate.tool_options(),
            )
        if self._truncated(response):
            raise IncompleteOutputException(last_completion=response)
        parsed = self._parse_completion(response, model, validate)
        match self._unwrap, direct:
            case False, _:
                return parsed
            case True, False if self._finalize_parsed_result is ModeHandler._finalize_parsed_result:
                return parsed  # The retry loop attaches cumulative usage and unwraps once.
        return self._finalize_parsed_result(model, response, parsed)


class JSONPromptHandler(StreamingModelState):
    """Inject a schema prompt into chat messages without mutating the caller's list."""

    _instruction: Callable[[Model], str] = staticmethod(schema_instruction)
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
            self._instruction(response_model),
            markdown=self._markdown,
            merge=self._merge_messages,
        )
        return response_model, prepared


class _TextDecoder:
    def __init__(self, handler: TextStream, name: str | None, options: _StreamOptions):
        self.extract = handler._extract_chunk_json
        self.truncated = handler._truncated
        self.slots = _slots(name, True, options)
        self.complete = options.get("require_complete", False)
        self.record = _FencedRecord() if handler._optional_fence and not self.complete else None
        self.last = None

    def feed(self, chunk: Any) -> tuple[str, ...]:
        try:
            if self.truncated(chunk):
                self.last = chunk
            text = self.extract(chunk, self.slots) if self.slots else self.extract(chunk)
            if self.record and text:
                text = self.record.feed(text)
            return () if text is None else (text,)
        except (AttributeError, IndexError):
            return ()  # Empty candidates and metadata-only events.

    def finish(self) -> tuple[()]:
        if self.slots:
            self.slots.finish()
        if self.complete and self.last is not None:
            raise IncompleteOutputException(last_completion=self.last)
        return ()


class _EventStream(StreamingResponseHandler):
    """Build one decoder per request, shared by sync and async provider adapters."""

    @abstractmethod
    def _decoder(self, name: str | None, options: _StreamOptions) -> StreamDecoder: ...

    def extract_streaming_json(
        self, completion: Iterable[Any], response_tool_name: str | None = None, **options: Unpack[_StreamOptions]
    ) -> Generator[str]:
        return decode(completion, self._decoder(response_tool_name, options))

    def extract_streaming_json_async(
        self, completion: AsyncIterable[Any], response_tool_name: str | None = None, **options: Unpack[_StreamOptions]
    ) -> AsyncGenerator[str]:
        return decode_async(completion, self._decoder(response_tool_name, options))

    def _bind(self, asynchronous: bool, options: Payload, lazy: bool, mode: Mode | None = None) -> StreamPlan:
        # Subclasses overriding an extractor needn't accept the private Markdown option.
        if options.get("single_model") is False and type(self).__dict__.get("_group_candidates"):
            options["_group_candidates"] = True
        sync, async_ = self.extract_streaming_json, self.extract_streaming_json_async
        read = partial(async_, **options) if asynchronous else partial(sync, **options)
        return StreamPlan(read, lazy, mode)


class TextStream(_EventStream):
    """Decode one text fragment per SDK event using per-stream limit state."""

    @abstractmethod
    def _extract_chunk_json(self, chunk: Any, slots: ToolSlots | None = None, /) -> str | None: ...

    _markdown = False
    _optional_fence = False
    _stream_name: Callable[[Model], str] | None = None

    def _stream_plan(
        self, model: Model, many: bool, asynchronous: bool, tool_name: str | None = None, **options: Any
    ) -> StreamPlan:
        if self._markdown and not many:
            sync, async_ = self.extract_streaming_json, self.extract_streaming_json_async
            if asynchronous:
                return StreamPlan(lambda events: extract_json_from_stream_async(async_(events), single_model=True))
            return StreamPlan(lambda events: extract_json_from_stream(sync(events), single_model=True))
        options["require_complete"] = many
        if self._stream_name:
            options["response_tool_name"] = tool_name or self._stream_name(model)
        return self._bind(asynchronous, options, self._lazy)

    def _decoder(self, name: str | None, options: _StreamOptions) -> _TextDecoder:
        return _TextDecoder(self, name, options)
