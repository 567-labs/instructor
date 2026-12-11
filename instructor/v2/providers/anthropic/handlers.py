"""Anthropic v2 mode handlers with DSL-aware parsing."""

from __future__ import annotations

import inspect
import json
import sys
import warnings
from collections.abc import Callable
from functools import cached_property, lru_cache
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import Field, TypeAdapter
from pydantic_core import to_json
from typing_extensions import TypeIs

if TYPE_CHECKING:  # pragma: no cover - typing only
    from anthropic.types import Message
    from anthropic.types.beta import BetaMessage

from instructor.v2.core.decorators import _publish
from instructor.v2.core.errors import ConfigurationError, malformed
from instructor.v2.core.handler import Context, Model, Payload, Request
from instructor.v2.core.json import extract_json_from_codeblock
from instructor.v2.core.media_http import is_http_url
from instructor.v2.core.messages import convert_messages as convert_messages_v1
from instructor.v2.core.messages import first_message, json_correction, tool_correction, with_messages
from instructor.v2.core.providers import Mode
from instructor.v2.core.streaming import TextStream
from instructor.v2.core.wire_schema import schema_instruction, wire_schema
from instructor.v2.dsl.parallel import ParallelBase as ParallelBase
from instructor.v2.dsl.simple_type import AdapterBase as AdapterBase
from instructor.v2.providers.anthropic.parallel import AnthropicParallelBase
from instructor.v2.providers.anthropic.parallel import handle_parallel_model as handle_anthropic_parallel_model
from instructor.v2.providers.anthropic.schema import tool_schema

from ..claude import System as System
from ..claude import SystemMessage, _system_parts, combine_system_messages, requires_auto_tool_choice
from ..claude import extract_system_messages as extract_system_messages


def serialize_message_content(content: Any) -> Any:
    """Serialize message content, converting Pydantic models to dicts."""

    if isinstance(content, str):
        return {"type": "text", "text": content}
    if isinstance(content, list):
        return [serialize_message_content(item) for item in content]
    if isinstance(content, dict):
        if isinstance(content.get("type"), str):
            return content
        return {k: serialize_message_content(v) for k, v in content.items()}
    from instructor.v2.core.multimodal import PDF, Audio, Image

    if isinstance(content, (Image, PDF)):
        return content.to_anthropic()
    if isinstance(content, Audio):
        source = str(content.source)
        if is_http_url(source):
            return {"type": "audio", "source": {"type": "url", "url": source}}
        return {
            "type": "audio",
            "source": {"type": "base64", "media_type": content.media_type, "data": content.data or source},
        }
    if hasattr(content, "model_dump"):
        return content.model_dump()
    return content


@lru_cache(maxsize=4)
def _params(create: Any, signature: Callable[..., inspect.Signature]) -> frozenset[str]:
    return frozenset(signature(create).parameters)


def _anthropic_messages_create_params() -> frozenset[str]:
    try:
        from anthropic.resources.messages import Messages

        return _params(Messages.create, inspect.signature)
    except (ImportError, AttributeError, TypeError, ValueError):
        return frozenset()


def _anthropic_supports_output_config() -> bool:
    return "output_config" in _anthropic_messages_create_params()


def _anthropic_supports_output_format() -> bool:
    return "output_format" in _anthropic_messages_create_params()


def _is_anthropic_message(response: object) -> TypeIs[Message | BetaMessage]:
    """An SDK instance already has its own module loaded, including beta messages."""
    return isinstance(response, getattr(sys.modules.get("anthropic.types.message"), "Message", ())) or isinstance(
        response, getattr(sys.modules.get("anthropic.types.beta.beta_message"), "BetaMessage", ())
    )


def process_messages_for_anthropic(messages: list[Payload]) -> list[Payload]:
    return [_turn(m) for m in messages]


def _turn(message: Payload, detect: bool = False) -> Payload:
    turn = message.copy()
    value = message.get("content")
    if isinstance(value, list):
        # Autodetection runs after preparation and only inspects bare strings.
        turn["content"] = [p if detect and isinstance(p, str) else serialize_message_content(p) for p in value]
    elif hasattr(value, "model_dump"):
        turn["content"] = serialize_message_content(value)
    return turn


def _prepare(kwargs: Payload, prompt: str | None = None, *, serialize: bool = True) -> Payload:
    """Separate system blocks from the remaining turns in one pass."""
    system: list[SystemMessage] = []
    turns: list[Payload] = []
    detect = bool(kwargs.get("autodetect_images"))
    for message in kwargs.get("messages", ()):
        if message["role"] == "system":
            system.extend(_system_parts(message.get("content")))
        else:
            turns.append(_turn(message, detect) if serialize else message)
    options = {**kwargs, "messages": turns}
    if prompt:
        system.append({"type": "text", "text": prompt})
    if system:
        options["system"] = combine_system_messages(kwargs.get("system"), system)
    return options


def _last_text(response: Any) -> str | None:
    blocks = getattr(response, "content", None) or ()
    return next((b.text for b in reversed(blocks) if getattr(b, "type", None) == "text"), None)


class AnthropicHandlerBase(TextStream):
    """Common utilities for Anthropic handlers."""

    mode: Mode

    @staticmethod
    def _truncated(chunk: Any) -> bool:
        return getattr(getattr(chunk, "delta", chunk), "stop_reason", None) == "max_tokens"

    def _extract_chunk_json(self, chunk: Any) -> str | None:
        if self.mode in (Mode.TOOLS, Mode.PARALLEL_TOOLS):
            return chunk.delta.partial_json
        if self.mode in (Mode.JSON, Mode.JSON_SCHEMA):
            return chunk.delta.text or None
        return None

    def convert_messages(self, messages: list[Payload], autodetect_images: bool = False) -> list[Payload]:
        tools = self.mode in (Mode.TOOLS, Mode.PARALLEL_TOOLS)
        mode = Mode.ANTHROPIC_TOOLS if tools else Mode.ANTHROPIC_JSON
        return convert_messages_v1(messages, mode, autodetect_images=autodetect_images)

    def handle_reask(self, kwargs: Payload, response: Message, exception: Exception) -> Payload:
        text = _last_text(response)
        attempt = "No text content found in response" if text is None else text
        return with_messages(kwargs, json_correction(exception, attempt))

    def _text(self, response: Any) -> str:
        if self.mode == Mode.JSON and hasattr(response, "choices"):
            return first_message(response, "Anthropic", self.mode).content
        if not _is_anthropic_message(response):
            raise malformed(response, self.mode.name, "Response must be an Anthropic Message")
        if (text := _last_text(response)) is not None:
            return text
        if self.mode == Mode.JSON:
            raise malformed(response, "MD_JSON", "No text content in response")
        raise malformed(response, "JSON_SCHEMA", "No text content found in structured output response")

    def _parse_completion(self, response: Any, model: Model, context: Context, strict: bool | None) -> Any:
        text = self._text(response)
        # Older SDKs downgrade structured output to a JSON prompt and may return a fence.
        if self._markdown or text.lstrip().startswith("```"):
            text = extract_json_from_codeblock(text)
        if self._markdown and not strict:
            return model.model_validate(json.loads(text, strict=False), context=context, strict=strict)
        return model.model_validate_json(text, context=context, strict=strict or None)


class AnthropicToolsHandler(AnthropicHandlerBase):
    mode = Mode.TOOLS

    @cached_property
    def _single_call(self) -> TypeAdapter[list[Any]]:
        # Only build the length validator when an invalid reply needs feedback.
        return TypeAdapter(Annotated[list[Any], Field(min_length=1, max_length=1)])

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        explicit = self.mode == Mode.PARALLEL_TOOLS
        model, parallel = self._prepare_tool_model(response_model, kwargs, explicit)
        if model is None:
            return None, _prepare(kwargs, serialize=not explicit)
        choose = "tool_choice" not in kwargs
        auto = not explicit and choose and requires_auto_tool_choice(kwargs.get("model"), kwargs.get("thinking"))
        prompt = "Return only the tool call and no additional text." if auto else None
        kwargs = _prepare(kwargs, prompt, serialize=not explicit)
        tools = handle_anthropic_parallel_model(model) if parallel else [tool_schema(model)]
        kwargs["tools"] = tools
        if choose:
            # Schema titles can differ from class names. Force one call only for single models.
            kwargs["tool_choice"] = (
                {"type": "auto"}
                if auto or parallel
                else {"type": "tool", "name": tools[0]["name"], "disable_parallel_tool_use": True}
            )
        return model, kwargs

    def handle_reask(self, kwargs: Payload, response: Message, exception: Exception) -> Payload:
        hint = tool_correction(exception)
        if not getattr(response, "content", None):
            return with_messages(kwargs, {"role": "user", "content": hint})

        blocks, results = [], []
        for block in response.content:
            try:
                blocks.append(block.model_dump(exclude_none=True))
            except TypeError:
                blocks.append(block.model_dump())
            # Every tool_use must have its own tool_result, even after a validation error.
            if block.type == "tool_use":
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": hint, "is_error": True})
        return with_messages(
            kwargs,
            {"role": "assistant", "content": blocks},
            {"role": "user", "content": results or tool_correction(exception, missing=True)},
        )

    def _parse_completion(self, response: Any, model: Model, context: Context, strict: bool | None) -> Any:
        if self.mode == Mode.PARALLEL_TOOLS or self._parallel(model):
            return AnthropicParallelBase._resolve(model).from_response(response, self.mode, context, strict)

        calls = [c.input for c in getattr(response, "content", None) or () if getattr(c, "type", None) == "tool_use"]
        if len(calls) != 1:
            # Preserve the original Pydantic error and its input on invalid cardinality.
            self._single_call.validate_python([json.dumps(args) for args in calls])
        return model.model_validate_json(to_json(calls[0]), context=context, strict=strict)


class AnthropicParallelToolsHandler(AnthropicToolsHandler):
    mode = Mode.PARALLEL_TOOLS


class AnthropicJSONHandler(AnthropicHandlerBase):
    mode = Mode.JSON
    _markdown = True

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        self._register_streaming_from_kwargs(response_model, kwargs)
        prompt = schema_instruction(response_model) if response_model is not None else None
        return response_model, _prepare(kwargs, prompt)


class AnthropicStructuredOutputsHandler(AnthropicHandlerBase):
    """Prefer GA output_config, then beta output_format, then a JSON prompt."""

    mode = Mode.JSON_SCHEMA

    def prepare_request(self, response_model: Model | None, kwargs: Payload) -> Request:
        if response_model is None:
            raise ConfigurationError("Anthropic structured output requires a `response_model`.")
        self._register_streaming_from_kwargs(response_model, kwargs)
        stable = _anthropic_supports_output_config()
        if not stable and not _anthropic_supports_output_format():
            warnings.warn(
                "Anthropic client does not support `output_config` or `output_format`, falling back to JSON mode instructions.",
                stacklevel=2,
            )
            return response_model, _prepare(kwargs, schema_instruction(response_model))

        import anthropic

        transform = getattr(anthropic, "transform_schema", None)
        if transform is None:
            warnings.warn(
                "For structured outputs use anthropic>=0.71.0. Falling back to response_model.model_json_schema().",
                stacklevel=2,
            )
        schema = wire_schema(response_model, transform) if transform else wire_schema(response_model)
        output = {"type": "json_schema", "schema": schema}
        options = _prepare(kwargs)
        options.pop("tools", None)
        options.pop("tool_choice", None)
        if stable:
            existing = options.get("output_config")
            # An SDK Omit sentinel has no fields to preserve.
            options["output_config"] = dict(existing if isinstance(existing, dict) else {}, format=output)
        else:
            options["output_format"] = output
            beta = "structured-outputs-2025-11-13"
            value = options.get("betas")
            betas = [value] if isinstance(value, str) else list(value or ())
            options["betas"] = betas if beta in betas else [*betas, beta]
        return response_model, options


_HANDLERS, __all__ = _publish(
    AnthropicToolsHandler, AnthropicParallelToolsHandler, AnthropicJSONHandler, AnthropicStructuredOutputsHandler
)
