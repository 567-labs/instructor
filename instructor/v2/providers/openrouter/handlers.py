"""OpenRouter v2 mode handlers."""

from __future__ import annotations

from instructor.v2.core.decorators import _publish
from instructor.v2.core.handler import Model, Payload, Request
from instructor.v2.core.messages import with_messages
from instructor.v2.core.providers import Mode
from instructor.v2.providers.openai.handlers import _HANDLERS as _CHAT
from instructor.v2.providers.openai.handlers import (
    OpenAIJSONSchemaHandler,
    handle_openrouter_structured_outputs,
    reask_default,
)


class OpenRouterJSONSchemaHandler(OpenAIJSONSchemaHandler):
    """Handler for OpenRouter structured outputs."""

    mode = Mode.JSON_SCHEMA

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        if response_model is None:
            return None, kwargs
        return handle_openrouter_structured_outputs(response_model, with_messages(kwargs))

    handle_reask = staticmethod(reask_default)


_HANDLERS, __all__ = _publish(OpenRouterJSONSchemaHandler)
_HANDLERS = _CHAT | _HANDLERS
