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
            part = part.model_copy(update={"text": apply_template(text, context)})
        parts.append(part)
    return message.model_copy(update={"parts": parts})
