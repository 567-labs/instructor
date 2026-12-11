from __future__ import annotations

import json
from operator import attrgetter
from typing import Any

from pydantic import BaseModel

from instructor.v2.core.decorators import _publish
from instructor.v2.core.errors import ConfigurationError, ResponseParsingError, check_stop
from instructor.v2.core.handler import CorrectionHandler
from instructor.v2.core.protocols import Context, Model, Payload, Request, Validation
from instructor.v2.core.providers import Mode
from instructor.v2.core.response_model import _ensure_schema
from instructor.v2.core.streaming import TextStream
from instructor.v2.core.tools import ToolSlots, named
from instructor.v2.dsl.parallel import VertexAIParallelBase, google_calls
from instructor.v2.providers.genai import utils
from instructor.v2.providers.genai.utils import reask_genai_structured_outputs, reask_genai_tools


def parse_genai_structured_outputs(
    response_model: Model, completion: Any, validation_context: Context = None, strict: bool | None = None
) -> BaseModel:
    return Validation(validation_context, strict).json(response_model, completion.text)


class _InvalidTool(ResponseParsingError, AssertionError):
    """An invalid GenAI call is retryable and remains catchable as in 1.x."""


def parse_genai_tools(
    response_model: Model,
    completion: Any,
    validation_context: Context = None,
    strict: bool | None = None,
    *,
    name: str | None = None,
) -> BaseModel:
    """Require one named function call even when Python assertions are disabled."""
    from google.genai import types

    name = name or response_model.__name__
    if isinstance(completion, types.GenerateContentResponse) and len(completion.candidates or ()) == 1:
        calls = named(list(google_calls(completion.candidates[0].content)), name)
        if len(calls) == 1:
            return Validation(validation_context, strict).decoded(response_model, calls[0].args)
    raise _InvalidTool(f"Expected one call to {name}", mode="GENAI_TOOLS", raw_response=completion)


class GenAIHandlerBase(CorrectionHandler, TextStream):
    """Common utilities shared across GenAI mode handlers."""

    mode: Mode | None = None

    def __init__(self, mode: Mode | None = None) -> None:
        super().__init__()
        self.mode = mode or self.mode

    _extract_system_instruction = staticmethod(utils._system)
    _wrap_streaming_model = staticmethod(utils._wrap_streaming_model)

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        raise NotImplementedError

    @staticmethod
    def _truncated(response: Any) -> bool:
        block = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
        return check_stop(
            response, utils.finish_reason(response), block if block != "BLOCKED_REASON_UNSPECIFIED" else None
        )

    def _extract_chunk_json(self, chunk: Any, slots: ToolSlots | None = None) -> str | None:
        if self.mode is not Mode.TOOLS:
            return utils.extract_gemini_chunk_text(chunk) or None
        calls = google_calls(utils.candidate_content(chunk))
        matches = [call for call in calls if not slots or slots.accept(call.name, call.name)]
        if slots and len(matches) > 1:
            raise _InvalidTool(f"Expected one call to {slots.name}", mode="GENAI_TOOLS", raw_response=chunk)
        return json.dumps(matches[0].args) if matches and matches[0].args is not None else None

    def _parse_completion(self, response: Any, model: Any, validate: Validation) -> Any:
        if self.mode is Mode.PARALLEL_TOOLS:
            return VertexAIParallelBase._resolve(model).from_response(
                response, self.mode, validate.context, validate.strict
            )
        if self.mode == Mode.TOOLS:
            return parse_genai_tools(model, response, validate.context, validate.strict, name=validate.tool_name)
        return parse_genai_structured_outputs(model, response, validate.context, validate.strict)

    @staticmethod
    def _reask(kwargs: Payload, response: Any, exception: Exception) -> Payload:  # noqa: ARG004
        return kwargs.copy()


class _GenAIRequestHandler(GenAIHandlerBase):
    def prepare_request(self, response_model: Any, kwargs: Payload) -> tuple[Any, Payload]:
        options = kwargs.copy()
        detect = bool(options.pop("autodetect_images", False))
        if response_model is None:
            return None, utils._configure_genai(options, None, detect)
        if self.mode is Mode.PARALLEL_TOOLS:
            if options.get("stream"):
                raise ConfigurationError("stream=True is not supported when using PARALLEL_TOOLS mode")
            calls = VertexAIParallelBase._resolve(response_model)
            return calls, utils._configure_genai(options, {}, detect, tools=calls.models)
        return utils._handle_genai(_ensure_schema(response_model), options, detect, tools=self.mode == Mode.TOOLS)


class GenAIToolsHandler(_GenAIRequestHandler):
    _stream_name = attrgetter("__name__")
    mode = Mode.TOOLS
    _reask = staticmethod(reask_genai_tools)


class GenAIStructuredOutputsHandler(_GenAIRequestHandler):
    mode = Mode.JSON
    _reask = staticmethod(reask_genai_structured_outputs)


class GenAIParallelToolsHandler(GenAIToolsHandler):
    mode = Mode.PARALLEL_TOOLS


_HANDLERS, _ = _publish(GenAIToolsHandler, GenAIStructuredOutputsHandler, GenAIParallelToolsHandler)
