"""DeepSeek shares Chat tools, but thinking mode rejects a forced function."""

from instructor.v2.core.decorators import _publish
from instructor.v2.core.protocols import Model, Payload, Request
from instructor.v2.providers.openai.handlers import _HANDLERS as _CHAT
from instructor.v2.providers.openai.handlers import OpenAIToolsHandler


class DeepSeekTools(OpenAIToolsHandler):
    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        thinking = (kwargs.get("extra_body") or {}).get("thinking") or {}
        if response_model is not None and thinking.get("type") != "disabled":
            kwargs = {"tool_choice": "auto", **kwargs}
        return super().prepare_request(response_model, kwargs)


_HANDLERS, __all__ = _publish(DeepSeekTools)
_HANDLERS = _CHAT | _HANDLERS
