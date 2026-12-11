"""Render unsigned content parts while retaining the native Google SDK types."""

from typing import Any

from instructor.v2.core.templating import Payload, Render


def _unsigned_text(part: Any) -> str | None:
    return None if getattr(part, "thought_signature", None) is not None else getattr(part, "text", None)


def process_message(message: Any, context: Payload, apply_template: Render) -> Any:
    if not getattr(message, "parts", None):
        return message
    parts = []
    for part in message.parts:
        if isinstance(text := _unsigned_text(part), str):
            value = apply_template(text, context)
            part = (
                part.model_copy(update={"text": value}) if hasattr(part, "model_copy") else type(part).from_text(value)
            )
        parts.append(part)
    return _with_parts(message, parts)


def _with_parts(message: Any, parts: list[Any]) -> Any:
    """Preserve GenAI model types and support older constructor-based SDKs."""
    if hasattr(message, "model_copy"):
        return message.model_copy(update={"parts": parts})
    return type(message)(role=message.role, parts=parts)
