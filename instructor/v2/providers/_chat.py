"""Chat envelopes, with one isolated decoder per completion."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterable, Generator, Iterable
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from instructor.v2.core.errors import IncompleteOutputException
from instructor.v2.core.handler import Context, Model, Payload
from instructor.v2.core.json import _JSONStream, extract_json_from_codeblock
from instructor.v2.core.messages import ChatFamily, first_message, text_from_content_blocks
from instructor.v2.core.mode import RESPONSES_MODES, Mode
from instructor.v2.core.streaming import StreamingResponseHandler, StreamPlan
from instructor.v2.dsl.iterable import _ToolCallStart
from instructor.v2.dsl.partial import PartialBase
from instructor.v2.providers.openai._responses import incomplete_message


@dataclass(slots=True)
class _ResponsesStreamResult:
    """Select one structured result. Native text extraction needs a successful terminal event."""

    tool_name: str | None
    text_only: bool = False
    ignored: set[int] = field(default_factory=set)
    index: int | None = None
    incomplete_response: Any = None
    completed: bool = False

    def delta(self, event: Any) -> str | None:
        kind = getattr(event, "type", None)
        if kind in ("error", "response.failed", "response.refusal.delta", "response.refusal.done"):
            raise IncompleteOutputException(
                last_completion=getattr(event, "response", event), message=f"Responses stream reported {kind}."
            )
        if kind == "response.incomplete":
            self.incomplete_response = event.response
        elif kind == "response.completed":
            self.completed = True
        elif kind == "response.output_item.added":
            item = event.item
            foreign = (
                self.tool_name
                and getattr(item, "type", None) == "function_call"
                and getattr(item, "name", None) != self.tool_name
            )
            if foreign or getattr(item, "phase", None) == "commentary":
                self.ignored.add(event.output_index)
        elif kind == "response.output_text.delta" or (
            not self.text_only and kind == "response.function_call_arguments.delta"
        ):
            index = getattr(event, "output_index", None)
            if index is not None and index not in self.ignored and getattr(event, "delta", None):
                if self.index is None:
                    self.index = index
                if index == self.index:
                    return event.delta
        return None

    def finish(self, require_complete: bool) -> None:
        if self.incomplete_response is not None and (require_complete or self.text_only):
            raise IncompleteOutputException(
                last_completion=self.incomplete_response, message=incomplete_message(self.incomplete_response)
            )
        if self.text_only and (not self.completed or self.index is None):
            raise IncompleteOutputException(message="Responses stream ended without a completed text answer.")


_CHAT_TEXT_MODES = (Mode.JSON, Mode.MD_JSON, Mode.JSON_SCHEMA)
_CHAT_TOOL_MODES = (Mode.TOOLS, Mode.TOOLS_STRICT, Mode.PARALLEL_TOOLS)


class _ChatStream:
    """Decode one completion. Report truncation only after downstream JSON is flushed."""

    def __init__(self, handler: ChatHandler, name: str | None, single_model: bool, require_complete: bool, group: bool):
        mode = handler.mode
        self.wrapped = handler._provider == "Mistral"
        self.mode = mode
        self.text = mode in _CHAT_TEXT_MODES
        self.markdown = _JSONStream(single_model, True, group) if mode == Mode.MD_JSON else None
        self.result = _ResponsesStreamResult(name, handler._text_only) if mode in RESPONSES_MODES else None
        self.single_model = single_model
        self.deferred: dict[int, list[str]] = {}
        self.require_complete = require_complete or (self.wrapped and not single_model)
        self.incomplete_chunk: Any = None

    def feed(self, chunk: Any) -> Iterable[str]:
        if self.result is not None:
            delta = self.result.delta(chunk)
            return () if delta is None else (delta,)
        event = getattr(chunk, "data", None) if self.wrapped else chunk
        choices = getattr(event, "choices", None)
        if not choices:
            return ()
        choice = choices[0]
        if self.require_complete and getattr(choice, "finish_reason", None) == "length":
            self.incomplete_chunk = chunk
        delta = getattr(choice, "delta", None)
        if self.text:
            text = getattr(delta, "content", None)
            if isinstance(text, list):
                text = text_from_content_blocks(text)
            return self.content(text) if text and isinstance(text, str) else ()
        if self.mode in _CHAT_TOOL_MODES:
            return self._tools(getattr(delta, "tool_calls", None))
        if self.mode == Mode.FUNCTIONS:
            Mode.warn_mode_functions_deprecation()
            if text := getattr(getattr(delta, "function_call", None), "arguments", None):
                return (text,)
        return ()

    def _tools(self, calls: Any) -> Generator[str]:
        for position, call in enumerate(calls or ()):
            arguments = getattr(getattr(call, "function", None), "arguments", None)
            if arguments is None or self.wrapped and not arguments:
                continue
            index = getattr(call, "index", None)
            yield from self.fragment(position if index is None else index, arguments)

    def content(self, text: str) -> Iterable[str]:
        return self.markdown.feed(text) if self.markdown else (text,)

    def fragment(self, index: int, value: str) -> tuple[str, ...]:
        if index == 0:
            return (value,)
        if not self.single_model:
            self.deferred.setdefault(index, []).append(value)
        return ()

    def finish(self) -> Generator[str]:
        for index in sorted(self.deferred):
            fragments = iter(self.deferred[index])
            yield _ToolCallStart(next(fragments))
            yield from fragments
        if self.markdown:
            yield from self.markdown.finish()
        if self.result is not None:
            self.result.finish(self.require_complete)
        if self.incomplete_chunk is not None:
            raise IncompleteOutputException(last_completion=self.incomplete_chunk)


class ChatHandler(StreamingResponseHandler):
    """Handle indexed calls, deltas and limits for chat-compatible completions."""

    _provider: ChatFamily = "OpenAI"
    _stream = _ChatStream
    _text_only = False
    mode: Mode

    def extract_streaming_json(
        self,
        completion: Iterable[Any],
        response_tool_name: str | None = None,
        *,
        single_model: bool = False,
        require_complete: bool = False,
        _group_candidates: bool = False,
    ) -> Generator[str]:
        state = self._stream(self, response_tool_name, single_model, require_complete, _group_candidates)
        for event in completion:
            yield from state.feed(event)
        yield from state.finish()

    async def extract_streaming_json_async(
        self,
        completion: AsyncIterable[Any],
        response_tool_name: str | None = None,
        *,
        single_model: bool = False,
        require_complete: bool = False,
        _group_candidates: bool = False,
    ) -> AsyncGenerator[str]:
        state = self._stream(self, response_tool_name, single_model, require_complete, _group_candidates)
        async for event in completion:
            for text in state.feed(event):
                yield text
        for text in state.finish():
            yield text

    def _stream_plan(self, model: Model, many: bool, asynchronous: bool) -> StreamPlan:
        options: Payload = {}
        openai = self._provider in ("OpenAI", "Writer")
        if self.mode is Mode.RESPONSES_TOOLS:
            options["response_tool_name"] = model.__name__
        elif not openai or self.mode is Mode.MD_JSON or self.mode in _CHAT_TOOL_MODES:
            options["single_model"] = not many
        if many and openai:
            options["require_complete"] = True
        # A subclass that overrides its extractor needn't accept private keywords.
        if many and type(self).__dict__.get("_group_candidates"):
            options["_group_candidates"] = True
        sync, async_ = self.extract_streaming_json, self.extract_streaming_json_async
        read = partial(async_, **options) if asynchronous else partial(sync, **options)
        return StreamPlan(read, lazy=openai and issubclass(model, PartialBase), mode=self.mode)

    def _message(self, response: Any) -> Any:
        return first_message(response, self._provider, self.mode)

    def _extract_text_content(self, response: Any) -> str:
        content = self._message(response).content
        if isinstance(content, list):
            return text_from_content_blocks(content) or ""
        return content or ""

    def _parse_json(self, response: Any, model: Model, context: Context, strict: bool | None) -> Any:
        text = self._extract_text_content(response)
        if self.mode == Mode.MD_JSON:
            text = extract_json_from_codeblock(text)
        return model.model_validate_json(text, context=context, strict=strict)

    _parse_completion = _parse_json
