"""Request-local stream routing with legacy direct-handler compatibility."""

from __future__ import annotations

import inspect
from abc import abstractmethod
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Generator, Iterable
from contextlib import contextmanager, suppress
from functools import partial
from typing import Any, NamedTuple, TypeGuard, cast, get_origin
from weakref import WeakKeyDictionary

from typing_extensions import TypeIs

from instructor.v2.core.errors import ConfigurationError, IncompleteOutputException
from instructor.v2.core.handler import Context, ModeHandler, Model, Payload, Request
from instructor.v2.core.json import _FencedRecord, extract_json_from_stream, extract_json_from_stream_async
from instructor.v2.core.messages import with_instruction
from instructor.v2.core.mode import Mode
from instructor.v2.core.protocols import ResponseParser, Validation
from instructor.v2.core.response_model import _ensure_schema
from instructor.v2.core.tools import ToolSlots, field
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
    lazy: bool = False
    mode: Mode | None = None


_DSL_PARSERS = (Extract.from_streaming_response.__func__, Extract.from_streaming_response_async.__func__)


class StreamingResponseHandler(StreamingModelState, ModeHandler):
    """Dispatch request-local streams and finalize provider-parsed completions."""

    _bare_streams = False
    _unwrap = True

    @abstractmethod
    def _stream_plan(
        self, model: Model, many: bool, asynchronous: bool, tool_name: str | None = None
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
    ) -> Any:
        model: Any = response_model
        many = issubclass(model, IterableBase)
        asynchronous = isinstance(response, AsyncIterable)
        plan = self._stream_plan(model, many, asynchronous, tool_name)
        parse = model.from_streaming_response_async if asynchronous else model.from_streaming_response
        options: Payload = {k: v for k, v in (("context", validation_context), ("strict", strict)) if v is not None}
        if plan.mode is not None and getattr(parse, "__func__", None) not in _DSL_PARSERS:
            with suppress(ValueError, TypeError):  # Extension methods may lack a signature.
                if "mode" in inspect.signature(parse).parameters:
                    options["mode"] = plan.mode
        result = parse(response, stream_extractor=plan.extract, **options)
        return result if asynchronous or many or lazy_partial or plan.lazy else list(result)

    @staticmethod
    def _truncated(_event: Any, /) -> bool:
        """Native adapters override this for both samples and streams. Chat checks the selected choice."""
        return False

    @abstractmethod
    def _parse_completion(self, response: Any, model: Any, validate: Validation, /) -> Any: ...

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
        # Writer uses the old prepare/parse marker only for a bare stream.
        if not stream and self._bare_streams:
            stream = False if hasattr(response, "choices") else None
        if self._should_parse_streaming(response_model, stream):
            return self._parse_streaming_response(
                response_model, response, validation_context, strict, tool_name=tool_name
            )
        if self._truncated(response):
            raise IncompleteOutputException(last_completion=response)
        parsed = self._parse_completion(response, response_model, Validation(validation_context, strict, tool_name))
        return self._finalize_parsed_result(response_model, response, parsed) if self._unwrap else parsed


def bind_parser(parser: ResponseParser, request: Payload) -> ResponseParser:
    """Capture the submitted name once. Schema hooks can change it between requests."""
    if getattr(parser, "__func__", None) is StreamingResponseHandler.parse_response:
        tools = request.get("tools")
        if not tools and (native := getattr(request.get("config"), "tools", None)):
            tools = getattr(native[0], "function_declarations", None)
        if isinstance(tools, list) and len(tools) == 1:
            tool = tools[0]
            if name := field(field(tool, "function") or tool, "name"):
                return partial(cast(Callable[..., Any], parser), tool_name=name)
    return parser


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
    def _extract_chunk_json(self, chunk: Any, slots: ToolSlots | None = None, /) -> str | None: ...

    @contextmanager
    def _decoder(self, require_complete: bool, name: str | None = None) -> Generator[Callable[[Any], str | None]]:
        slots = ToolSlots(name, single=True) if name else None
        last = None
        record = _FencedRecord() if self._optional_fence and not require_complete else None

        def read(chunk: Any) -> str | None:
            nonlocal last
            try:
                if self._truncated(chunk) and require_complete:
                    last = chunk
                text = self._extract_chunk_json(chunk, slots) if slots else self._extract_chunk_json(chunk)
                return record.feed(text) if record is not None and text else text
            except (AttributeError, IndexError):
                return None  # Empty candidates and metadata-only events.

        yield read
        if slots:
            slots.finish()
        if last is not None:
            raise IncompleteOutputException(last_completion=last)

    _lazy = False
    _markdown = False
    _optional_fence = False

    def _stream_plan(self, model: Model, many: bool, asynchronous: bool, tool_name: str | None = None) -> StreamPlan:  # noqa: ARG002
        sync, async_ = self.extract_streaming_json, self.extract_streaming_json_async
        if self._markdown and not many:
            if asynchronous:
                return StreamPlan(lambda events: extract_json_from_stream_async(async_(events), single_model=True))
            return StreamPlan(lambda events: extract_json_from_stream(sync(events), single_model=True))
        options: Payload = {"require_complete": many}
        if tool_name:
            options["response_tool_name"] = tool_name
        read = partial(async_, **options) if asynchronous else partial(sync, **options)
        return StreamPlan(read, lazy=self._lazy)

    def extract_streaming_json(
        self, completion: Iterable[Any], *, require_complete: bool = False, response_tool_name: str | None = None
    ) -> Generator[str]:
        with self._decoder(require_complete, response_tool_name) as read:
            for chunk in completion:
                if (text := read(chunk)) is not None:
                    yield text

    async def extract_streaming_json_async(
        self, completion: AsyncIterable[Any], *, require_complete: bool = False, response_tool_name: str | None = None
    ) -> AsyncGenerator[str]:
        with self._decoder(require_complete, response_tool_name) as read:
            async for chunk in completion:
                if (text := read(chunk)) is not None:
                    yield text
