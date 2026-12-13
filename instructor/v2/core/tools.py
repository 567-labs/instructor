"""Match a result to the function that was declared on the wire."""

from __future__ import annotations

import json
from typing import Any, TypeVar

from instructor.v2.core.errors import IncompleteOutputException, malformed

T = TypeVar("T")


def field(obj: Any, key: str, default: Any = None) -> Any:
    """Read both SDK objects and JSONL batch records."""
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def class_name(model: type, submitted: str | None = None) -> str:
    """Prefer the submitted declaration on protocols that name tools after classes."""
    return submitted or model.__name__


class ResultTool(dict[str, Any]):
    """Track a generated declaration across hook edits without adding a wire field."""


def _google_declarations(request: dict[str, Any]) -> Any:
    groups = field(request.get("config"), "tools")
    if groups and len(groups) == 1:
        return field(groups[0], "function_declarations") or field(groups[0], "functionDeclarations")
    return groups  # More than one tool group also makes anonymous replies ambiguous.


def _declaration(request: dict[str, Any], previous: object = None) -> tuple[Any, bool]:
    """Keep the original declaration identifiable if a hook adds other tools."""
    tools = request.get("tools") or field(request.get("toolConfig"), "tools") or _google_declarations(request)
    match tools:
        case [tool]:
            return field(tool, "function") or field(tool, "toolSpec") or tool, False
        case [_, _, *_]:
            return next((t for t in tools if isinstance(t, ResultTool)), previous), True
        case _:
            return None, False


def tool_selection(
    request: dict[str, Any], expected: str | None = None, *, previous: object = None
) -> tuple[str | None, bool]:
    """Freeze the name after hooks have run, before the SDK or response hooks can edit it."""
    tool, mixed = _declaration(request, previous)
    if tool is None:
        return expected, mixed
    name = field(tool, "name")
    if not name or (expected and expected != name and not isinstance(tool, ResultTool)):
        return expected, True
    return name, mixed


def submitted_tool(request: dict[str, Any]) -> str | None:
    return tool_selection(request)[0]


def named(calls: list[T], name: str | None, *, allow_unnamed: bool = True) -> list[T]:
    # Older saved completions can omit the name of their only tool.
    if name is None:
        return calls if allow_unnamed else []
    if allow_unnamed and len(calls) == 1 and field(calls[0], "name") in (name, None, ""):
        return calls
    return [call for call in calls if field(call, "name") == name]


def function_json(
    response: Any, calls: Any, name: str | None, legacy: Any = None, *, require_name: bool = False
) -> str:
    functions = [field(call, "function") for call in calls] if calls else [legacy]
    match named(functions, name, allow_unnamed=not require_name):
        case [] | [None, *_]:
            reason = "No tool calls or function call found in response"
            raise malformed(response, "TOOLS", f"{reason} for {name}" if name else reason)
        case [call]:
            args = field(call, "arguments")
        case _:
            raise malformed(response, "TOOLS", f"Expected a single call to {name}")
    match args:
        case None:
            raise malformed(response, "TOOLS", "Tool call arguments missing in response")
        case str():
            return args
    try:
        return json.dumps(args)
    except TypeError as exc:
        raise malformed(response, "TOOLS", "Tool call arguments must be JSON-serializable") from exc


class ToolSlots:
    """A stream sends the function name once. Later fragments identify only its slot."""

    def __init__(self, name: str, single: bool, *, require_name: bool = False):
        self.require_name = require_name
        self.name = name
        self.single = single
        self.selected: dict[int | str, bool] = {}
        self.found = False

    def accept(self, index: int | str, name: str | None) -> bool:
        wanted = name == self.name if name else not self.require_name
        previous = self.selected.get(index)
        if previous is not None and name and previous != wanted:
            raise IncompleteOutputException(message="The tool changed during a streamed call.")
        if previous is not None:
            return previous
        if wanted and self.found and self.single:
            raise IncompleteOutputException(message=f"Expected one streamed call to {self.name}.")
        self.selected[index] = wanted
        self.found |= wanted
        return wanted

    def finish(self) -> None:
        if not self.found and (self.selected or self.require_name):
            raise IncompleteOutputException(message=f"No streamed call to {self.name}.")
