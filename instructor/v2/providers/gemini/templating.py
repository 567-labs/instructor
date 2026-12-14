"""Gemini-specific message templating helpers."""

from __future__ import annotations

from instructor.v2.core.templating import Payload, Render


def process_message(message: Payload, context: Payload, apply_template: Render) -> Payload:
    """Apply templates to Gemini message content."""
    if isinstance(message.get("parts"), list):
        message["parts"] = [
            apply_template(part, context) if isinstance(part, str) else part for part in message["parts"]
        ]
    return message
