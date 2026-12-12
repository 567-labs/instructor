"""DSL stream ownership and compatibility extractors."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterable, Callable, Generator, Iterable
from contextlib import aclosing, closing, nullcontext
from inspect import isawaitable
from typing import Any, ClassVar, Generic, TypeVar, cast

from instructor.v2.core.mode import Mode

T = TypeVar("T")
Events = TypeVar("Events", bound=Iterable[Any])
AsyncEvents = TypeVar("AsyncEvents", bound=AsyncIterable[Any])
Chunks = Generator[str]
AsyncChunks = AsyncGenerator[str]
Extractor = Callable[[Events], Chunks]
AsyncExtractor = Callable[[AsyncEvents], AsyncChunks]
Callback = Callable[..., Any] | None
Parser = Callable[..., Generator[T]]
AsyncParser = Callable[..., AsyncGenerator[T]]


class _ToolCallStart(str):
    """A text fragment that starts a separate tool call in the string extractor API."""


def _required(extractor: T | None) -> T:
    if extractor is None:
        raise ValueError("stream_extractor is required for streaming responses")
    return extractor


def _ownership(stream: Any, parent: object = None):
    return aclosing(stream) if stream is not parent and callable(getattr(stream, "aclose", None)) else nullcontext()


def owned(source: object, consume: Callable[[], Iterable[T]], *prefix: T) -> Generator[T]:
    """Enter cleanup now, without pulling any data. close() skips unstarted generators."""

    def relay() -> Generator[T | None]:
        try:
            yield None
            yield from prefix
            yield from consume()
        finally:
            if callable(close := getattr(source, "close", None)):
                close()

    stream = relay()
    next(stream)  # Consume the only non-T item before exposing the generator.
    return cast(Generator[T], stream)


def _responses(mode: Mode, callback: Callback) -> Callable[[Any], tuple[str | None, Any]]:
    if mode not in (Mode.RESPONSES_TOOLS, Mode.RESPONSES_TOOLS_WITH_INBUILT_TOOLS):
        raise TypeError(f"Expected a stream extractor for {mode}")
    from openai.types.responses import (
        ResponseFunctionCallArgumentsDeltaEvent,
        ResponseReasoningSummaryTextDeltaEvent,
        ResponseReasoningSummaryTextDoneEvent,
    )

    def decode(event: Any) -> tuple[str | None, Any]:
        if isinstance(event, ResponseFunctionCallArgumentsDeltaEvent):
            return event.delta, None
        if callback and isinstance(
            event, (ResponseReasoningSummaryTextDeltaEvent, ResponseReasoningSummaryTextDoneEvent)
        ):
            return None, callback(event)
        return None, None

    return decode


class Extract(Generic[T]):
    """Own the provider stream and pass extracted chunks to the chosen DSL parser."""

    _parser_name: ClassVar[str]

    @classmethod
    def from_streaming_response(
        cls,
        completion: Events,
        stream_extractor: Extractor[Events],
        chunk_parser: Parser[T] | None = None,
        *,
        task_parser: Parser[T] | None = None,
        **kwargs: Any,
    ) -> Generator[T]:
        parser = chunk_parser or task_parser or getattr(cls, cls._parser_name)

        def consume() -> Generator[T]:
            chunks = _required(stream_extractor)(completion)
            # yield from already closes the parser on early exit.
            with (
                closing(chunks)
                if chunks is not completion and callable(getattr(chunks, "close", None))
                else nullcontext()
            ):
                yield from parser(chunks, **kwargs)

        return owned(completion, consume)

    @classmethod
    def from_streaming_response_async(
        cls,
        completion: AsyncEvents,
        stream_extractor: AsyncExtractor[AsyncEvents],
        chunk_parser: AsyncParser[T] | None = None,
        *,
        task_parser: AsyncParser[T] | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[T]:
        parser = chunk_parser or task_parser or getattr(cls, cls._parser_name + "_async")

        async def relay() -> AsyncGenerator[T | None]:
            try:
                yield None
                chunks = _required(stream_extractor)(completion)
                async with _ownership(chunks, completion):
                    items = parser(chunks, **kwargs)
                    async with _ownership(items, chunks):
                        async for item in items:
                            yield item
            finally:
                close = getattr(completion, "aclose", None) or getattr(completion, "close", None)
                if callable(close) and isawaitable(result := close()):
                    await result

        stream = relay()
        # The first yield is unconditional and precedes every await. The awaitable
        # completes synchronously there, arming aclose() without reading an event.
        next(stream.asend(None).__await__(), None)
        return cast(AsyncGenerator[T], stream)

    @staticmethod
    def extract_json(
        completion: Events, stream_extractor: Extractor[Events] | Mode | None, on_event: Callback = None
    ) -> Chunks:
        if isinstance(stream_extractor, Mode):
            decode = _responses(stream_extractor, on_event)
            for event in completion:
                delta, _ = decode(event)
                if delta is not None:
                    yield delta
        else:
            yield from _required(stream_extractor)(completion)

    @staticmethod
    async def extract_json_async(
        completion: AsyncEvents, stream_extractor: AsyncExtractor[AsyncEvents] | Mode | None, on_event: Callback = None
    ) -> AsyncChunks:
        if isinstance(stream_extractor, Mode):
            decode = _responses(stream_extractor, on_event)
            async for event in completion:
                delta, result = decode(event)
                if delta is not None:
                    yield delta
                elif isawaitable(result):
                    await result
        else:
            async for chunk in _required(stream_extractor)(completion):
                yield chunk
