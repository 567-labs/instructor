"""Chat envelopes, with one isolated decoder per completion."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterable, Generator, Iterable
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from instructor.v2.core.errors import IncompleteOutputException, check_stop, malformed
from instructor.v2.core.handler import CorrectionHandler
from instructor.v2.core.json import _JSONStream, extract_json_from_codeblock
from instructor.v2.core.messages import ChatFamily, first_message, message_text
from instructor.v2.core.mode import RESPONSES_MODES, Mode
from instructor.v2.core.protocols import Model, Payload, Validation
from instructor.v2.core.streaming import StreamingResponseHandler, StreamPlan
from instructor.v2.core.tools import ToolSlots, function_json
from instructor.v2.core.wire_schema import schema_title
from instructor.v2.dsl.iterable import _ToolCallStart
from instructor.v2.dsl.parallel import ParallelBase
from instructor.v2.dsl.partial import PartialBase
from instructor.v2.providers.openai._responses import checked_output, incomplete_message


@dataclass(slots=True)
class _ResponsesStreamResult:
    """Select one structured result. Native text extraction needs a successful terminal event."""

    target: ToolSlots | None
    text_only: bool = False
    ignored: set[int] = field(default_factory=set)
    index: int | None = None
    incomplete_response: Any = None
    completed: bool = False

    def delta(self, event: Any) -> str | None:
        kind = getattr(event, "type", None)
        if kind != "response.output_text.delta" and (
            self.text_only or kind != "response.function_call_arguments.delta"
        ):
            self._observe(kind, event)
            return None
        index, delta = getattr(event, "output_index", None), getattr(event, "delta", None)
        if not delta or index is None or index in self.ignored or self.index not in (None, index):
            return None
        self.index = index
        return delta

    def _observe(self, kind: str | None, event: Any) -> None:
        if kind in ("error", "response.failed", "response.refusal.delta", "response.refusal.done"):
            raise IncompleteOutputException(
                last_completion=getattr(event, "response", event), message=f"Responses stream reported {kind}."
            )
        if kind == "response.incomplete":
            self.incomplete_response = event.response
        elif kind == "response.completed":
            checked_output(getattr(event, "response", None))
            self.completed = True
        elif kind == "response.output_item.added":
            item = event.item
            foreign = (
                self.target
                and getattr(item, "type", None) == "function_call"
                and not self.target.accept(event.output_index, getattr(item, "name", None))
            )
            if foreign or getattr(item, "phase", None) == "commentary":
                self.ignored.add(event.output_index)

    def finish(self, require_complete: bool) -> None:
        if self.incomplete_response is not None and (require_complete or self.text_only):
            raise IncompleteOutputException(
                last_completion=self.incomplete_response, message=incomplete_message(self.incomplete_response)
            )
        if self.target and self.index is None:
            self.target.finish()
        if self.text_only and (not self.completed or self.index is None):
            raise IncompleteOutputException(message="Responses stream ended without a completed text answer.")


_CHAT_TEXT_MODES = (Mode.JSON, Mode.MD_JSON, Mode.JSON_SCHEMA)
_CHAT_TOOL_MODES = (Mode.TOOLS, Mode.TOOLS_STRICT, Mode.PARALLEL_TOOLS, Mode.FUNCTIONS)


class _ChatStream:
    """Decode one completion. Report truncation only after downstream JSON is flushed."""

    def __init__(self, handler: ChatHandler, name: str | None, single_model: bool, require_complete: bool, group: bool):
        mode = handler.mode
        self.wrapped = handler._provider == "Mistral"
        self.mode = mode
        self.text = mode in _CHAT_TEXT_MODES
        self.markdown = _JSONStream(single_model, True, group) if mode == Mode.MD_JSON else None
        responses = mode in RESPONSES_MODES
        target = ToolSlots(name, single_model and not responses) if name else None
        self.result = _ResponsesStreamResult(target, handler._text_only) if responses else None
        self.target = target if mode in _CHAT_TOOL_MODES else None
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
        delta = getattr(choice, "delta", None)
        if (
            check_stop(chunk, getattr(choice, "finish_reason", None), getattr(delta, "refusal", None))
            and self.require_complete
        ):
            self.incomplete_chunk = chunk
        return self._delta(delta)

    def _delta(self, delta: Any) -> Iterable[str]:
        if self.text:
            text = message_text(getattr(delta, "content", None))
            return self.content(text) if text and isinstance(text, str) else ()
        if self.mode not in _CHAT_TOOL_MODES:
            return ()
        if calls := getattr(delta, "tool_calls", None):
            return self._tools(calls)
        # Old saved streams carry a single function_call even after mode normalization.
        if (function := getattr(delta, "function_call", None)) and self._accepted(0, function):
            args = getattr(function, "arguments", None)
            return (args,) if args else ()
        return ()

    def _accepted(self, index: int, function: Any) -> bool:
        return self.target is None or self.target.accept(index, getattr(function, "name", None))

    def arguments(self, calls: Any, slots: dict[str, int] | None = None) -> Generator[tuple[int, Any]]:
        for position, call in enumerate(calls or ()):
            slot = getattr(call, "index", None)
            if slot is None and slots is not None and (identity := getattr(call, "id", None)):
                slot = slots.setdefault(identity, position)
            index = position if slot is None else slot
            function = getattr(call, "function", None)
            if function is not None and self._accepted(index, function):
                yield index, getattr(function, "arguments", None)

    def _tools(self, calls: Any) -> Generator[str]:
        for index, arguments in self.arguments(calls):
            if arguments is not None and (arguments or not self.wrapped):
                yield from self.fragment(index, arguments)

    def content(self, text: str) -> Iterable[str]:
        return self.markdown.feed(text) if self.markdown else (text,)

    def fragment(self, index: int, value: str) -> tuple[str, ...]:
        if index == 0 or self.single_model and self.target is not None:
            return (value,)
        if not self.single_model:
            self.deferred.setdefault(index, []).append(value)
        return ()

    def finish(self) -> Generator[str]:
        if self.target:
            self.target.finish()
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


class ChatHandler(CorrectionHandler, StreamingResponseHandler):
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

    def _stream_plan(self, model: Model, many: bool, asynchronous: bool, tool_name: str | None = None) -> StreamPlan:
        options: Payload = {}
        openai = self._provider in ("OpenAI", "Writer")
        if self.mode is Mode.RESPONSES_TOOLS:
            options["response_tool_name"] = tool_name or model.__name__
        elif not openai or self.mode is Mode.MD_JSON or self.mode in _CHAT_TOOL_MODES:
            options["single_model"] = not many
        if self.mode in _CHAT_TOOL_MODES:
            options["response_tool_name"] = tool_name or (
                model.__name__ if self._provider == "xAI" else schema_title(model)
            )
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
        return message_text(self._message(response).content)

    _missing_tool: str | None = None

    def _extract_tool_call_json(self, response: Any, name: str | None = None) -> str:
        message = self._message(response)
        calls = getattr(message, "tool_calls", None)
        if not calls and self._missing_tool:
            label = self.mode.name if self._provider == "Mistral" else self.mode.value
            raise malformed(response, label, self._missing_tool)
        return function_json(response, calls, name, getattr(message, "function_call", None))

    def _parse_parallel(self, response: Any, model: Any, validate: Validation) -> Any:
        return ParallelBase._resolve(model).from_response(response, self.mode, validate.context, validate.strict)

    def _parse_completion(self, response: Any, model: Model, validate: Validation) -> Any:
        if self.mode not in _CHAT_TOOL_MODES:
            text = self._extract_text_content(response)
            return validate.json(model, extract_json_from_codeblock(text) if self.mode == Mode.MD_JSON else text)
        if self.mode is Mode.PARALLEL_TOOLS or self._parallel(model):
            return self._parse_parallel(response, model, validate)
        return validate.json(model, self._extract_tool_call_json(response, validate.tool_name or schema_title(model)))
