"""Optional, bounded validation feedback for provider retry messages."""

from dataclasses import replace
from typing import Any, get_args

from pydantic import ValidationError
from pydantic_core import ErrorType

from instructor.v2.core.registry import ModeHandlers

_CODES = {code: code for code in get_args(ErrorType)}


def _summary(exception: Exception, model: Any) -> str:
    text = "Return the complete result matching the schema."
    if not isinstance(exception, ValidationError):
        return text

    fields = {name: name[:48] for name in getattr(model, "model_fields", ()) if name.isidentifier()}
    problems: dict[str, None] = {}
    for issue in exception.errors(include_input=False, include_context=False, include_url=False):
        # Nested dictionary keys, custom codes and rendered messages can come from input.
        field = fields.get(next(iter(issue["loc"]), None), "result")
        code = _CODES.get(issue["type"], "invalid")
        problems[f"{field} ({code})"] = None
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
