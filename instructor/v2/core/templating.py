"""Render user-supplied templates without editing the original request."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from textwrap import dedent
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar

from instructor._optional import require
from instructor.v2.core.messages import _adapter, copy_blocks, copy_message
from instructor.v2.core.protocols import Context, Payload
from instructor.v2.core.providers import Mode, Provider, provider_from_mode

if TYPE_CHECKING:
    from jinja2 import Template

Render = Callable[[str, Payload], str]
M = TypeVar("M")
_TEXT_BLOCK_TYPES = {
    Provider.BEDROCK: ("text", None),
    Provider.OPENAI: ("text", "input_text"),
    Provider.AZURE_OPENAI: ("text", "input_text"),
}


def _compile(text: str) -> Template:
    jinja = require("jinja2", "templates")
    from jinja2.sandbox import SandboxedEnvironment

    return SandboxedEnvironment(undefined=jinja.StrictUndefined).from_string(text)


# Cache bounded template source only. Render context and output are per call.
_short_template = lru_cache(maxsize=64)(_compile)


def apply_template(text: str, context: Payload) -> str:
    if "{{" in text or "{%" in text or "{#" in text:
        template = _short_template(text) if len(text) <= 4096 else _compile(text)
        return dedent(template.render(**context))
    if "\r" not in text and "\n" not in text and not text[:1].isspace():
        return text
    # Jinja normalizes line endings and strips one final newline.
    return dedent(text.replace("\r\n", "\n").replace("\r", "\n").removesuffix("\n"))


def render_text_blocks(blocks: list[Any], context: Payload, render: Render, provider: Provider) -> None:
    text_types = _TEXT_BLOCK_TYPES.get(provider, ("text",))
    for block in blocks:
        if isinstance(block, dict) and block.get("type") in text_types and isinstance(block.get("text"), str):
            block["text"] = render(block["text"], context)


class _TextField(NamedTuple):
    key: str

    def process_message(self, message: Payload, context: Payload, apply_template: Render) -> Payload:
        if isinstance(text := message.get(self.key), str):
            message[self.key] = apply_template(text, context)
        return message


def process_message(message: M, context: Payload, provider: Provider) -> M:
    """Delegate native structures before considering compatible chat formats."""
    is_dict = isinstance(message, dict)
    turn = message if is_dict else {}
    match turn.get("content"):
        case _ if provider == Provider.GENAI or (not is_dict and getattr(message, "parts", None)):
            target = "genai"
        case list() as blocks if provider in _TEXT_BLOCK_TYPES:
            render_text_blocks(blocks, context, apply_template, provider)
            return message
        case str() | list() as content:
            target = "openai" if isinstance(content, str) else "anthropic"
        case _ if isinstance(turn.get("parts"), list):
            target = "gemini"
        case _ if isinstance(turn.get("message"), str):
            target = "cohere"
        case _:
            return message
    return _adapter(target, "templating").process_message(message, context, apply_template)


def _render_preamble(options: Payload, context: Payload, provider: Provider) -> str:
    if "message" in options:
        options["message"] = apply_template(options["message"], context)
        options.setdefault("chat_history", [])
        return "chat_history"
    system = options.get("system") if provider in (Provider.ANTHROPIC, Provider.BEDROCK) else None
    if isinstance(system, list):
        options["system"] = copy_blocks(system)
        render_text_blocks(options["system"], context, apply_template, provider)
    elif isinstance(system, str):
        options["system"] = apply_template(system, context)
    return "messages" if options.get("messages") else "contents"


def handle_templating(
    kwargs: Payload, mode: Mode, provider: Provider | Context = None, context: Context = None
) -> Payload:
    """Render the system prompt and the history selected by the request envelope."""
    if context is None and isinstance(provider, dict):
        context, provider = provider, None
    if not context:
        return kwargs
    if not isinstance(provider, Provider):
        provider = provider_from_mode(mode, Provider.OPENAI)
    options = kwargs.copy()
    if isinstance(options, list):
        return options
    key = _render_preamble(options, context, provider)
    if turns := options.get(key):
        options[key] = [process_message(copy_message(m), context, provider) for m in turns]
    return options
