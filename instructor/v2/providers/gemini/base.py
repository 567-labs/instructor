"""Response handling for all three Google SDKs."""

from __future__ import annotations

import json
from abc import abstractmethod
from collections.abc import Iterable
from typing import Any, Literal, cast

from pydantic import BaseModel

from instructor.v2.core.errors import malformed
from instructor.v2.core.handler import Context, ModeHandler, Model, Payload, Request
from instructor.v2.core.mode import Mode
from instructor.v2.core.protocols import Validation
from instructor.v2.core.streaming import TextStream
from instructor.v2.dsl.parallel import ParallelBase

from .utils import extract_gemini_chunk_text, is_truncated_at_max_tokens


def append_turns(kwargs: Payload, *turns: Any) -> Payload:
    previous = kwargs.get("contents") or ()
    return dict(kwargs, contents=[*previous, *(turn for turn in turns if turn is not None)])


def parse_json_text(
    response_model: Model, completion: Any, validation_context: Context = None, strict: bool | None = None
) -> BaseModel:
    return Validation(validation_context, strict).json(response_model, completion.text)


def _response_text(response: Any) -> str | None:
    """The legacy SDK raises ValueError for blocked or empty candidates."""
    try:
        return getattr(response, "text", None)
    except ValueError:
        return None


def _candidate(response: Any) -> Any:
    candidates = getattr(response, "candidates", None)
    return getattr(candidates[0], "content", None) if candidates else None


def _call(parts: Iterable[Any]) -> Any:
    # Protobuf can supply an empty function_call on text and reasoning parts.
    for part in parts:
        call = getattr(part, "function_call", None)
        if call is not None and getattr(call, "name", None) != "" and not getattr(part, "thought", False):
            return call
    return None


def _arguments(completion: Any, *, required: Literal["Gemini", "VertexAI"] | None = None) -> Any:
    """A stream can contain metadata only. A completed tool response needs arguments."""
    call = _call(getattr(_candidate(completion), "parts", None) or ())
    args = getattr(call, "args", None)
    if call is not None and (args is None or (required is None and not isinstance(args, dict))):
        # Convert protobuf maps to plain dicts before JSON encoding.
        try:
            args = type(call).to_dict(call).get("args")
        except (AttributeError, TypeError, ValueError):
            args = None
    if args is None and required:
        missing = "tool call" if call is None else "tool call args"
        raise malformed(completion, required.upper() + "_TOOLS", f"No {missing} found in {required} response")
    return args


class GoogleResponse(TextStream):
    mode: Mode | None
    _parallel_mode: Mode | None = None
    _truncated = staticmethod(is_truncated_at_max_tokens)

    _chunk_text = staticmethod(extract_gemini_chunk_text)

    def _extract_chunk_json(self, chunk: Any) -> str | None:
        if self.mode != Mode.TOOLS:
            return self._chunk_text(chunk) or None
        args = _arguments(chunk)
        return json.dumps(args) if args is not None else None

    @abstractmethod
    def _read(self, model: Model, response: Any, context: Context, strict: bool | None, /) -> Any: ...

    _parse_streaming = TextStream._parse_streaming_response
    _finalize = staticmethod(ModeHandler._finalize_parsed_result)

    def _parse_completion(self, response: Any, model: Model | ParallelBase, validate: Validation) -> Any:
        if isinstance(model, ParallelBase) and self._parallel_mode is not None:
            return model.from_response(
                response, mode=self._parallel_mode, validation_context=validate.context, strict=validate.strict
            )
        return self._read(cast(Model, model), response, *validate)


class GoogleHandler(GoogleResponse):
    """The legacy SDKs use a per-mode pair of request and correction functions."""

    _parallel_mode = Mode.VERTEXAI_PARALLEL_TOOLS

    @staticmethod
    @abstractmethod
    def _request(model: Any, kwargs: Payload, /) -> Request: ...

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        return self._request(response_model, kwargs.copy())
