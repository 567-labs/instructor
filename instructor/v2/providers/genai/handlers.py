from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from instructor.v2.core.decorators import _publish
from instructor.v2.core.errors import ResponseParsingError
from instructor.v2.core.messages import tool_correction
from instructor.v2.core.multimodal import extract_genai_multimodal_content
from instructor.v2.core.protocols import Context, Model, Payload, Request, Validation
from instructor.v2.core.providers import Mode
from instructor.v2.core.response_model import _ensure_schema
from instructor.v2.dsl.simple_type import AdapterBase
from instructor.v2.providers.gemini import utils as gemini_utils
from instructor.v2.providers.gemini.base import GoogleResponse, _call, _candidate, append_turns
from instructor.v2.providers.gemini.base import parse_json_text as parse_genai_structured_outputs


def _correction(kwargs: Payload, content: Any, part: Any) -> Payload:
    from google.genai import types

    return append_turns(kwargs, content, types.Content(role="user", parts=[part]))


def reask_genai_tools(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    from google.genai import types

    message = tool_correction(exception)
    first = None
    for candidate in getattr(response, "candidates", None) or ():
        content = getattr(candidate, "content", None)
        if first is None:
            first = content
        call = _call(getattr(content, "parts", None) or ())
        if call is not None:
            error = types.Part.from_function_response(name=call.name, response={"error": message})
            return _correction(kwargs, content, error)
    return _correction(kwargs, first, types.Part.from_text(text=message))


def reask_genai_structured_outputs(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    from google.genai import types

    previous = _candidate(response)
    part = types.Part.from_text(
        text=f"Validation Error found:\n{exception}\n"
        "Generate a response that fixes these errors and matches the response model."
    )
    return _correction(kwargs, previous if getattr(previous, "parts", None) else None, part)


_is_truncated_at_max_tokens = gemini_utils.is_truncated_at_max_tokens


class _InvalidTool(ResponseParsingError, AssertionError):
    """An invalid GenAI call is retryable and remains catchable as in 1.x."""


def parse_genai_tools(
    response_model: Model, completion: Any, validation_context: Context = None, strict: bool | None = None
) -> BaseModel:
    """Require one named function call even when Python assertions are disabled."""
    from google.genai import types

    name = gemini_utils._get_model_name(response_model)
    if isinstance(completion, types.GenerateContentResponse) and len(completion.candidates or ()) == 1:
        content = completion.candidates[0].content
        parts = [p for p in getattr(content, "parts", None) or () if not getattr(p, "thought", False)]
        call = getattr(parts[0], "function_call", None) if len(parts) == 1 else None
        if call is not None and call.name == name:
            return Validation(validation_context, strict).python(response_model, call.args)
    raise _InvalidTool(f"Expected one call to {name}", mode="GENAI_TOOLS", raw_response=completion)


class GenAIHandlerBase(GoogleResponse):
    """Common utilities shared across GenAI mode handlers."""

    mode: Mode | None = None

    def __init__(self, mode: Mode | None = None) -> None:
        super().__init__()
        self.mode = mode or self.mode

    _extract_system_instruction = staticmethod(gemini_utils._system)
    _wrap_streaming_model = staticmethod(gemini_utils._wrap_streaming_model)

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        raise NotImplementedError

    def _read(self, model: Model, response: Any, context: Context, strict: bool | None) -> Any:
        parse = parse_genai_tools if self.mode == Mode.TOOLS else parse_genai_structured_outputs
        parsed: Any = parse(model, response, context, strict)
        return parsed.content if isinstance(parsed, AdapterBase) else parsed

    def handle_reask(self, kwargs: Payload, response: Any, exception: Exception) -> Payload:  # noqa: ARG002
        return kwargs.copy()


class _GenAIRequestHandler(GenAIHandlerBase):
    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        options = kwargs.copy()
        detect = bool(options.pop("autodetect_images", False))
        if response_model is None:
            return None, gemini_utils._configure_genai(options, None, detect, extract_genai_multimodal_content)
        return gemini_utils._handle_genai(
            _ensure_schema(response_model), options, detect, tools=self.mode == Mode.TOOLS
        )


class GenAIToolsHandler(_GenAIRequestHandler):
    mode = Mode.TOOLS
    handle_reask = staticmethod(reask_genai_tools)


class GenAIStructuredOutputsHandler(_GenAIRequestHandler):
    mode = Mode.JSON
    handle_reask = staticmethod(reask_genai_structured_outputs)


_HANDLERS, _ = _publish(GenAIToolsHandler, GenAIStructuredOutputsHandler)
