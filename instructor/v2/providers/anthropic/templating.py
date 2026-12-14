"""Anthropic-specific message templating helpers."""

from __future__ import annotations

from instructor.v2.core.providers import Provider
from instructor.v2.core.templating import Payload, Render, render_text_blocks


def process_message(message: Payload, context: Payload, apply_template: Render) -> Payload:
    """Apply templates to Anthropic message content."""
    if isinstance(message.get("content"), list):
        render_text_blocks(message["content"], context, apply_template, Provider.ANTHROPIC)
    return message
