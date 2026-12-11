"""Optional, bounded validation feedback for provider retry messages."""

from dataclasses import replace
from typing import Any, get_args

from pydantic import ValidationError
from pydantic_core import ErrorType

from instructor.v2.core.registry import ModeHandlers

_CODES = frozenset(get_args(ErrorType))


def _summary(exception: Exception, model: Any) -> str:
    text = "Return the complete result matching the schema."
    if not isinstance(exception, ValidationError):
        return text

    fields = getattr(model, "model_fields", {})
    problems: dict[str, None] = {}
    for issue in exception.errors(include_input=False, include_context=False, include_url=False):
        # Nested dictionary keys, custom codes and rendered messages can come from input.
        key = issue["loc"][0] if issue["loc"] else None
        field = key if isinstance(key, str) and key in fields and key.isidentifier() else "result"
        code = issue["type"] if issue["type"] in _CODES else "invalid"
        problems[f"{field[:48]} ({code})"] = None
        if len(problems) == 6:
            break
    return text + " Correct " + ", ".join(problems) + "."


def compact_reasks(handlers: ModeHandlers, model: Any) -> ModeHandlers:
    """Substitute only the message sent to the provider. Hooks keep the original error."""

    def reask(kwargs: dict[str, Any], response: Any, exception: Exception) -> dict[str, Any]:
        return handlers.reask_handler(
            kwargs=kwargs, response=response, exception=ValueError(_summary(exception, model))
        )

    return replace(handlers, reask_handler=reask)
