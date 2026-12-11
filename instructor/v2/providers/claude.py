"""Claude system messages and tool selection, independent of the transport."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any, Literal, TypedDict, get_args

from instructor.models import _ClaudeAuto, _Haiku

_Choice = Literal["auto", "tool"]
_CHOICES: dict[str, _Choice] = {
    name.removeprefix("anthropic/"): choice
    for choice, models in (("auto", _ClaudeAuto), ("tool", _Haiku))
    for name in get_args(models)
}
_FAMILY = re.compile(r"(?:^|[./:])(claude-[a-z]+-\d+[.-]\d+)(?:$|[-:@])", re.IGNORECASE)


def adaptive_tool_choice(model: object) -> _Choice | None:
    """Choose a tool policy for a supported family, including hosted and dated IDs."""
    if isinstance(model, str) and (match := _FAMILY.search(model)):
        return _CHOICES.get(match[1].lower().replace(".", "-"))
    return None


def requires_auto_tool_choice(model: object, thinking: Mapping[str, object] | None) -> bool:
    """Read the same thinking flag from a native SDK TypedDict or Converse options."""
    return (isinstance(thinking, Mapping) and thinking.get("type") in ("enabled", "adaptive")) or adaptive_tool_choice(
        model
    ) == "auto"


class SystemMessage(TypedDict, total=False):
    type: str
    text: str
    cache_control: dict[str, str]


System = str | list[SystemMessage]


def _blocks(system: System) -> list[SystemMessage]:
    return [SystemMessage(type="text", text=system)] if isinstance(system, str) else system


def combine_system_messages(existing_system: System | None, new_system: System) -> System:
    """Keep string-only systems flat and preserve native blocks in mixed systems."""
    if not isinstance(new_system, (str, list)) or not isinstance(existing_system, (str, list, type(None))):
        raise ValueError(
            f"System messages must be strings or lists, got {type(existing_system)} and {type(new_system)}"
        )
    if existing_system is None:
        return new_system
    if isinstance(existing_system, str) and isinstance(new_system, str):
        return f"{existing_system}\n\n{new_system}"
    return _blocks(existing_system) + _blocks(new_system)


def extract_system_messages(messages: list[dict[str, Any]]) -> list[SystemMessage]:
    return [block for m in messages if m.get("role") == "system" for block in _system_parts(m.get("content"))]


def _system_parts(content: Any) -> Iterator[SystemMessage]:
    for part in content if isinstance(content, list) else (content,):
        if not part:
            continue
        if isinstance(part, str):
            yield {"type": "text", "text": part}
        elif isinstance(part, dict):
            yield SystemMessage(**part)
        else:
            raise ValueError(f"Unsupported content type: {type(part)}")
