"""DSL stream ownership and compatibility extractors."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterable, Callable, Generator, Iterable
from contextlib import aclosing, closing, nullcontext
from inspect import isawaitable
from typing import Any, ClassVar, Generic, Protocol, TypeVar, cast

from instructor.v2.core.mode import RESPONSES_MODES, Mode

T = TypeVar("T")
E = TypeVar("E", contravariant=True)
Item = TypeVar("Item", covariant=True)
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


class Decoder(Protocol[E, Item]):
    """Transform streamed events and finish only when the input ends normally."""

    def feed(self, event: E, /) -> Iterable[Item]: ...

    def finish(self) -> Iterable[Item]: ...


def decode(events: Iterable[E], state: Decoder[E, T]) -> Generator[T]:
    feed = state.feed
    for event in events:
        yield from feed(event)
    yield from state.finish()


async def decode_async(events: AsyncIterable[E], state: Decoder[E, T]) -> AsyncGenerator[T]:
    feed = state.feed
    async for event in events:
        for item in feed(event):
            yield item
    for item in state.finish():
        yield item


async def _close_async(source: object) -> None:
    close = getattr(source, "aclose", None) or getattr(source, "close", None)
    if callable(close) and isawaitable(result := close()):
        await result


def _required(extractor: T | None) -> T:
    if extractor is None:
        raise ValueError("stream_extractor is required for streaming responses")
    return extractor


def _ownership(stream: Any, parent: object = None, manager: type[aclosing | closing] = aclosing):
    method = "aclose" if manager is aclosing else "close"
    if stream is parent or not callable(getattr(stream, method, None)):
        return nullcontext(stream)
    return manager(stream)


def owned(source: object, consume: Callable[[], Iterable[T]], *prefix: T) -> Generator[T]:
    """Enter cleanup now, without pulling any data. close() skips unstarted generators."""

    def relay() -> Generator[T | None]:
        try:
            yield None
            yield from prefix
            yield from consume()
        finally:
            # A lazy source can acquire its handle on the first read.
            if callable(close := getattr(source, "close", None)):
                close()

    stream = relay()
    next(stream)  # Consume the only non-T item before exposing the generator.
    return cast(Generator[T], stream)


def _responses(mode: Mode, callback: Callback) -> Callable[[Any], tuple[str | None, Any]]:
    if mode not in RESPONSES_MODES:
        raise TypeError(f"Expected a stream extractor for {mode}")

    def decode(event: Any) -> tuple[str | None, Any]:
        match getattr(event, "type", None):
            case "response.function_call_arguments.delta":
                return getattr(event, "delta", None), None
            case "response.reasoning_summary_text.delta" | "response.reasoning_summary_text.done" if callback:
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
            with _ownership(chunks, completion, closing):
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
                async with _ownership(chunks, completion), _ownership(parser(chunks, **kwargs), chunks) as items:
                    async for item in items:
                        yield item
            finally:
                await _close_async(completion)

        stream = relay()
        # The first yield is unconditional and precedes every await. The awaitable
        # completes synchronously there, arming aclose() without reading an event.
        next(stream.asend(None).__await__(), None)
        return cast(AsyncGenerator[T], stream)

    @staticmethod
    def extract_json(
        completion: Events, stream_extractor: Extractor[Events] | Mode | None, on_event: Callback = None
    ) -> Chunks:
        if not isinstance(stream_extractor, Mode):
            yield from _required(stream_extractor)(completion)
            return
        decode = _responses(stream_extractor, on_event)
        for event in completion:
            delta, _ = decode(event)
            if delta is not None:
                yield delta

    @staticmethod
    async def extract_json_async(
        completion: AsyncEvents, stream_extractor: AsyncExtractor[AsyncEvents] | Mode | None, on_event: Callback = None
    ) -> AsyncChunks:
        if not isinstance(stream_extractor, Mode):
            async for chunk in _required(stream_extractor)(completion):
                yield chunk
            return
        decode = _responses(stream_extractor, on_event)
        async for event in completion:
            match decode(event):
                case (delta, _) if delta is not None:
                    yield delta
                case (_, result) if isawaitable(result):
                    await result
