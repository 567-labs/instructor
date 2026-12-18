"""Google GenAI-specific message templating helpers."""

from __future__ import annotations

from typing import Any, Callable


def _render_part(
    part: Any,
    context: dict[str, Any],
    apply_template: Callable[[str, dict[str, Any]], str],
) -> Any:
    if isinstance(getattr(part, "text", None), str):
        return part.model_copy(update={"text": apply_template(part.text, context)})
    return part


def process_message(
    message: Any,
    context: dict[str, Any],
    apply_template: Callable[[str, dict[str, Any]], str],
) -> Any:
    """Apply templates to GenAI Content parts."""
    from google.genai import types

    return types.Content(
        role=message.role,
        parts=[_render_part(part, context, apply_template) for part in message.parts],
    )


def render_system_instruction(
    system_instruction: Any,
    context: dict[str, Any],
    apply_template: Callable[[str, dict[str, Any]], str],
) -> Any:
    """Apply templates to a GenAI GenerateContentConfig system_instruction value."""
    if isinstance(system_instruction, str):
        return apply_template(system_instruction, context)
    if isinstance(system_instruction, list):
        return [
            render_system_instruction(item, context, apply_template)
            for item in system_instruction
        ]
    if hasattr(system_instruction, "parts") and isinstance(
        system_instruction.parts, list
    ):
        return process_message(system_instruction, context, apply_template)
    return _render_part(system_instruction, context, apply_template)
