"""Chat envelopes, with one isolated decoder per completion."""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable
from typing import Any

from instructor.v2.core.errors import IncompleteOutputException, check_stop, malformed
from instructor.v2.core.handler import CorrectionHandler
from instructor.v2.core.json import _JSONStream, extract_json_from_codeblock
from instructor.v2.core.messages import ChatFamily, first_message, message_text
from instructor.v2.core.mode import Mode
from instructor.v2.core.protocols import Model, Validation
from instructor.v2.core.streaming import StreamDecoder, StreamPlan, _EventStream, _slots, _StreamOptions
from instructor.v2.core.tools import function_json
from instructor.v2.core.wire_schema import schema_title
from instructor.v2.dsl._stream import _ToolCallStart
from instructor.v2.dsl.parallel import ParallelBase
from instructor.v2.dsl.partial import PartialBase

_CHAT_TEXT_MODES = (Mode.JSON, Mode.MD_JSON, Mode.JSON_SCHEMA)
_CHAT_TOOL_MODES = (Mode.TOOLS, Mode.TOOLS_STRICT, Mode.PARALLEL_TOOLS, Mode.FUNCTIONS)


class _ChatStream:
    """Decode one completion. Report truncation only after downstream JSON is flushed."""

    def __init__(self, handler: ChatHandler, name: str | None, options: _StreamOptions):
        mode = handler.mode
        single_model = options.get("single_model", False)
        group = options.get("_group_candidates", False)
        self.wrapped = handler._provider == "Mistral"
        self.mode = mode
        self.text = mode in _CHAT_TEXT_MODES
        self.markdown = _JSONStream(single_model, True, group) if mode == Mode.MD_JSON else None
        self.target = _slots(name, single_model, options) if mode in _CHAT_TOOL_MODES else None
        self.single_model = single_model
        self.deferred: dict[int, list[str]] = {}
        self.require_complete = options.get("require_complete", False) or (
            handler._provider in ("Mistral", "xAI") and not single_model
        )
        self.incomplete_chunk: Any = None

    def feed(self, chunk: Any) -> Iterable[str]:
        event = getattr(chunk, "data", None) if self.wrapped else chunk
        choices = getattr(event, "choices", None)
        if not choices:
            return ()
        choice = choices[0]
        delta = getattr(choice, "delta", None)
        if check_stop(chunk, getattr(choice, "finish_reason", None), getattr(delta, "refusal", None)):
            self.incomplete_chunk = chunk
        return self._delta(delta)

    def _delta(self, delta: Any) -> Iterable[str]:
        if self.text:
            return self.content(message_text(getattr(delta, "content", None)))
        if self.mode not in _CHAT_TOOL_MODES:
            return ()
        if calls := getattr(delta, "tool_calls", None):
            return self._tools(calls)
        # Old saved streams carry a single function_call even after mode normalization.
        function = getattr(delta, "function_call", None)
        if self._accepted(0, function) and (args := getattr(function, "arguments", None)):
            return (args,)
        return ()

    def _accepted(self, index: int, function: Any) -> bool:
        return function is not None and (
            self.target is None or self.target.accept(index, getattr(function, "name", None))
        )

    def arguments(self, calls: Iterable[Any], slots: dict[str, int] | None = None) -> Generator[tuple[int, Any]]:
        for position, call in enumerate(calls):
            index = getattr(call, "index", None)
            match index:
                case None if slots is not None and (identity := getattr(call, "id", None)):
                    index = slots.setdefault(identity, position)
                case None:
                    index = position
            function = getattr(call, "function", None)
            if self._accepted(index, function):
                yield index, getattr(function, "arguments", None)

    def _tools(self, calls: Any) -> Generator[str]:
        for index, arguments in self.arguments(calls):
            if arguments is not None and (arguments or not self.wrapped):
                yield from self.fragment(index, arguments)

    def content(self, text: str) -> Iterable[str]:
        if not text or not isinstance(text, str):
            return ()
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
        if self.require_complete and self.incomplete_chunk is not None:
            raise IncompleteOutputException(last_completion=self.incomplete_chunk)


class ChatHandler(CorrectionHandler, _EventStream):
    """Handle indexed calls, deltas and limits for chat-compatible completions."""

    _provider: ChatFamily = "OpenAI"
    _name: Callable[[Model, str | None], str] = staticmethod(schema_title)
    _named_modes: tuple[Mode, ...] = _CHAT_TOOL_MODES
    _openai_stream = False
    _stream = _ChatStream
    mode: Mode

    def _decoder(self, name: str | None, options: _StreamOptions) -> StreamDecoder:
        return self._stream(self, name, options)

    def _stream_plan(
        self, model: Model, many: bool, asynchronous: bool, tool_name: str | None = None, **options: Any
    ) -> StreamPlan:
        if self.mode in self._named_modes:
            options["response_tool_name"] = self._name(model, tool_name)
        if not self._openai_stream or self.mode in (*_CHAT_TOOL_MODES, Mode.MD_JSON):
            options["single_model"] = not many
        if many and self._openai_stream:
            options["require_complete"] = True
        lazy = self._openai_stream and issubclass(model, PartialBase)
        return self._bind(asynchronous, options, lazy, self.mode)

    def _message(self, response: Any) -> Any:
        return first_message(response, self._provider, self.mode)

    def _extract_text_content(self, response: Any) -> str:
        return message_text(self._message(response).content)

    _missing_tool: str | None = None

    def _extract_tool_call_json(self, response: Any, name: str | None = None, require_name: bool = False) -> str:
        message = self._message(response)
        calls = getattr(message, "tool_calls", None)
        if not calls and self._missing_tool:
            label = self.mode.name if self._provider == "Mistral" else self.mode.value
            raise malformed(response, label, self._missing_tool)
        return function_json(response, calls, name, getattr(message, "function_call", None), require_name=require_name)

    def _parse_parallel(self, response: Any, model: Any, validate: Validation) -> Any:
        return ParallelBase._resolve(model).from_response(response, self.mode, validate.context, validate.strict)

    def _parse_completion(self, response: Any, model: Model, validate: Validation) -> Any:
        if self.mode not in _CHAT_TOOL_MODES:
            text = self._extract_text_content(response)
            return validate.json(model, extract_json_from_codeblock(text) if self.mode == Mode.MD_JSON else text)
        if self.mode is Mode.PARALLEL_TOOLS or self._parallel(model):
            return self._parse_parallel(response, model, validate)
        name = self._name(model, validate.tool_name)
        return validate.json(model, self._extract_tool_call_json(response, name, **validate.tool_options()))
