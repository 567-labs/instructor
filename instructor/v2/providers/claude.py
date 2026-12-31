"""Claude tool-choice rules shared by Anthropic and Bedrock Converse."""

from __future__ import annotations

import re


def requires_auto_tool_choice(
    model: object, thinking: dict[str, object] | None
) -> bool:
    if isinstance(thinking, dict) and thinking.get("type") in ("enabled", "adaptive"):
        return True
    return (
        isinstance(model, str)
        and re.search(
            r"(?:^|[./:])claude-(?:(?:opus|sonnet)-5[.-][56]|(?:fable|mythos)-5[.-][12])(?:$|[-:@])",
            model,
            flags=re.IGNORECASE,
        )
        is not None
    )
