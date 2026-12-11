"""OpenRouter v2 mode handlers."""

from instructor.v2.core.decorators import _publish
from instructor.v2.providers.openai.handlers import _HANDLERS as _CHAT
from instructor.v2.providers.openai.handlers import OpenAIJSONSchemaHandler, reask_default
from instructor.v2.providers.openai.handlers import (
    handle_openrouter_structured_outputs as handle_openrouter_structured_outputs,
)


class OpenRouterJSONSchemaHandler(OpenAIJSONSchemaHandler):
    handle_reask = staticmethod(reask_default)


_HANDLERS, __all__ = _publish(OpenRouterJSONSchemaHandler)
_HANDLERS = _CHAT | _HANDLERS
