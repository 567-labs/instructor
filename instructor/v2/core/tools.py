"""Match a result to the function that was declared on the wire."""

from __future__ import annotations

import json
from typing import Any, TypeVar

from instructor.v2.core.errors import IncompleteOutputException, malformed

T = TypeVar("T")


def field(obj: Any, key: str) -> Any:
    """Read both SDK objects and JSONL batch records."""
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def submitted_tool(request: dict[str, Any]) -> str | None:
    """Read the actual declaration after request hooks and before the SDK call."""
    tools = request.get("tools")
    if not tools and (config := request.get("toolConfig")):
        tools = config.get("tools")
    if not tools and (native := getattr(request.get("config"), "tools", None)):
        tools = getattr(native[0], "function_declarations", None)
    if isinstance(tools, list) and len(tools) == 1:
        tool = tools[0]
        return field(field(tool, "function") or field(tool, "toolSpec") or tool, "name")
    return None


def named(calls: list[T], name: str | None) -> list[T]:
    # Older saved completions can omit the name of their only tool.
    if name is None:
        return calls
    if len(calls) == 1:
        actual = field(calls[0], "name")
        return calls if not actual or actual == name else []
    return [call for call in calls if field(call, "name") == name]


def function_json(response: Any, calls: Any, name: str | None, legacy: Any = None) -> str:
    functions = [field(call, "function") for call in calls] if calls else [legacy]
    matches = named(functions, name)
    if not matches or matches[0] is None:
        reason = "No tool calls or function call found in response"
        raise malformed(response, "TOOLS", f"{reason} for {name}" if name else reason)
    if len(matches) > 1:
        raise malformed(response, "TOOLS", f"Expected a single call to {name}")
    args = field(matches[0], "arguments")
    if args is None:
        raise malformed(response, "TOOLS", "Tool call arguments missing in response")
    if isinstance(args, str):
        return args
    try:
        return json.dumps(args)
    except TypeError as exc:
        raise malformed(response, "TOOLS", "Tool call arguments must be JSON-serializable") from exc


class ToolSlots:
    """A stream sends the function name once. Later fragments identify only its slot."""

    def __init__(self, name: str, single: bool):
        self.name = name
        self.single = single
        self.selected: dict[int | str, bool] = {}
        self.found = False

    def accept(self, index: int | str, name: str | None) -> bool:
        wanted = not name or name == self.name
        if (previous := self.selected.get(index)) is not None:
            if name and previous != wanted:
                raise IncompleteOutputException(message="The tool changed during a streamed call.")
            return previous
        if wanted and self.found and self.single:
            raise IncompleteOutputException(message=f"Expected one streamed call to {self.name}.")
        self.selected[index] = wanted
        self.found |= wanted
        return wanted

    def finish(self) -> None:
        if self.selected and not self.found:
            raise IncompleteOutputException(message=f"No streamed call to {self.name}.")
