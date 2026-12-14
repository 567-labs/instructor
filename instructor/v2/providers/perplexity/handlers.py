"""Perplexity v2 mode handlers."""

from __future__ import annotations

from instructor.v2.core.decorators import _publish
from instructor.v2.core.handler import Model, Payload, Request
from instructor.v2.core.providers import Mode
from instructor.v2.providers.openai.handlers import OpenAIMDJSONHandler, reask_md_json
from instructor.v2.providers.openai.schema import prepare_gateway_schema as handle_perplexity_json

reask_perplexity_json = reask_md_json


class PerplexityMDJSONHandler(OpenAIMDJSONHandler):
    """Handler for Perplexity JSON mode."""

    mode = Mode.MD_JSON

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        if response_model is None:
            return None, kwargs
        return handle_perplexity_json(response_model, kwargs.copy())


_HANDLERS, __all__ = _publish(PerplexityMDJSONHandler)
