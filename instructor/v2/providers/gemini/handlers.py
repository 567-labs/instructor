"""Gemini v2 mode handlers."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from pydantic import BaseModel

from instructor.v2.core.decorators import _publish
from instructor.v2.core.errors import malformed
from instructor.v2.core.function_calls import _validate_model_from_json
from instructor.v2.core.handler import Context, Model, Payload
from instructor.v2.core.json import extract_json_from_codeblock
from instructor.v2.core.providers import Mode
from instructor.v2.providers.gemini.base import GoogleHandler, _arguments, _call, _response_text, append_turns
from instructor.v2.providers.gemini.utils import handle_gemini_json, handle_gemini_tools


def reask_gemini_tools(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    try:
        parts = getattr(response, "parts", None) or ()
    except ValueError:  # Blocked candidates have no readable parts.
        parts = ()
    error = f"Validation Error(s) found:\n{exception}"
    recall = "Recall the function arguments correctly and fix the errors"
    call = _call(parts)
    if getattr(call, "name", None):
        glm = import_module("google.ai.generativelanguage")

        reply = glm.FunctionResponse(name=call.name, response={"error": error})
        return append_turns(
            kwargs,
            {"role": "model", "parts": [glm.FunctionCall(name=call.name, args=call.args)]},
            {"role": "function", "parts": [glm.Part(function_response=reply)]},
            {"role": "user", "parts": [recall]},
        )
    text = _response_text(response)
    previous = {"role": "model", "parts": [text]} if text else None
    return append_turns(kwargs, previous, {"role": "user", "parts": [f"{error}\n{recall}"]})


def reask_gemini_json(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    text = _response_text(response) or "<no readable text in the previous response>"
    prompt = f"Correct the following JSON response, based on the errors given below:\n\nJSON:\n{text}\n\nExceptions:\n{exception}"
    return append_turns(kwargs, {"role": "user", "parts": [prompt]})


def parse_gemini_json(
    response_model: Model, completion: Any, validation_context: Context = None, strict: bool | None = None
) -> BaseModel:
    """Parse Gemini text JSON responses."""
    text = _response_text(completion)
    if text is None:
        raise malformed(
            completion,
            "GEMINI_JSON",
            "Unable to extract JSON from completion text. The response may have been blocked or empty.",
        )
    return _validate_model_from_json(response_model, extract_json_from_codeblock(text), validation_context, strict)


def parse_gemini_tools(
    response_model: Model, completion: Any, validation_context: Context = None, strict: bool | None = None
) -> BaseModel:
    """Parse Gemini tool-call responses."""
    args = _arguments(completion, required="Gemini")
    return response_model.model_validate(args, context=validation_context, strict=strict)


class GeminiHandlerBase(GoogleHandler):
    def _read(self, model: Model, response: Any, context: Context, strict: bool | None) -> Any:
        parse = parse_gemini_tools if self.mode == Mode.TOOLS else parse_gemini_json
        return parse(model, response, context, strict)


class GeminiToolsHandler(GeminiHandlerBase):
    mode = Mode.TOOLS
    _request = staticmethod(handle_gemini_tools)
    handle_reask = staticmethod(reask_gemini_tools)


class GeminiJSONHandler(GeminiHandlerBase):
    mode = Mode.MD_JSON
    _markdown = True
    _request = staticmethod(handle_gemini_json)
    handle_reask = staticmethod(reask_gemini_json)


_HANDLERS, __all__ = _publish(GeminiToolsHandler, GeminiJSONHandler)
