"""Responses request and result formats, shared by SDK objects and batch JSON."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from instructor._types import Payload
from instructor.v2.core.errors import IncompleteOutputException
from instructor.v2.core.tools import ToolSlots, named
from instructor.v2.core.tools import field as _get

_FUNCTIONS = ("function_call", "tool_call")
_CALLS = (*_FUNCTIONS, "custom_tool_call")
_CHANNELS = {"message": "response.output_text.delta", "function_call": "response.function_call_arguments.delta"}


def response_block(part: Payload) -> Payload:
    """Translate Chat's nested media fields. Native blocks keep their metadata."""
    match part.get("type"):
        case "text":
            return dict(part, type="input_text")
        case "image_url":
            image = dict(part["image_url"])
            return {**part, "type": "input_image", "image_url": image.pop("url"), **image}
        case "file":
            return {**{k: v for k, v in part.items() if k != "file"}, **part["file"], "type": "input_file"}
    return part


def _tool_calls(turn: Payload, call_types: dict[str, str]) -> Iterator[Payload]:
    if turn.get("content"):
        yield {k: v for k, v in turn.items() if k != "tool_calls"}
    for call in turn["tool_calls"]:
        kind = call.get("type", "function")
        wire = "custom_tool_call" if kind == "custom" else "function_call"
        call_types[call["id"]] = wire
        yield dict(type=wire, call_id=call["id"], **call[kind])


def _item_dict(item: Any) -> Payload:
    if isinstance(item, dict):
        return item
    return dict(item) if isinstance(item, Mapping) else item.model_dump(mode="json", by_alias=True, exclude_unset=True)


def response_inputs(turns: Iterable[Any]) -> Iterator[Payload]:
    """Preserve native items and expand Chat tool turns using their original call IDs."""
    call_types: dict[str, str] = {}
    for turn in map(_item_dict, turns):
        match turn:
            case {"type": _}:
                yield turn
            case {"role": "tool"}:
                ref, output = turn["tool_call_id"], turn["content"]
                kind = call_types.get(ref, "function_call") + "_output"
                content = list(map(response_block, output)) if isinstance(output, list) else output
                yield dict(type=kind, call_id=ref, output=content)
            case {"tool_calls": calls} if calls:
                yield from _tool_calls(turn, call_types)
            case _:
                yield turn


def response_tool(tool: Any) -> Any:
    if isinstance(tool, dict) and (kind := tool.get("type")) in ("function", "custom") and kind in tool:
        return {"type": kind, **tool[kind]}
    # Caller tools may be declarations from an earlier request. Discard its result marker.
    return dict(tool) if isinstance(tool, dict) else tool


def incomplete_message(response: Any) -> str:
    reason = _get(_get(response, "incomplete_details"), "reason")
    suffix = "" if reason is None else f" due to {reason}"
    return f"The Responses API output is incomplete{suffix}."


def _empty_args(value: Any) -> bool:
    return not value or isinstance(value, str) and value.strip() in ("", "{}")


def _items(output: Iterable[Any] | None, kind: str) -> Iterator[Any]:
    return (item for item in output or () if _get(item, "type") == kind)


def _filter_responses_tool_calls(
    output_items: list[Any] | None, target: str | None = None, *, require_name: bool = False
) -> list[Any]:
    """Accept an unnamed legacy result only when no other tool could have supplied it."""
    calls = [
        item
        for item in output_items or ()
        if (kind := _get(item, "type")) in _FUNCTIONS or (kind is None and _get(item, "arguments", ...) is not ...)
    ]
    if target is None and len(calls) > 1:
        # Old reasks may lack the request. Only replay a unanimous, named group.
        first = _get(calls[0], "name")
        require_name = require_name or not first or any(_get(call, "name") != first for call in calls)
    return named(calls, target, allow_unnamed=not require_name)


def _response_calls(response: Any, tool: str | None, require_name: bool) -> list[Any]:
    tools = _get(response, "tools") or ()
    if count := len(tools):
        require_name = require_name or count != 1 or not tool or _get(tools[0], "name") != tool
    return _filter_responses_tool_calls(_get(response, "output"), tool, require_name=require_name)


def _arguments(response: Any, tool: str, require_name: bool) -> str | None:
    for call in _response_calls(response, tool, require_name):
        value = _get(call, "arguments")
        if _empty_args(value):
            logging.getLogger("instructor").warning("Responses tool '%s' returned empty arguments.", tool)
        if value:
            return value
    return None


def checked_output(response: Any) -> list[Any]:
    """The terminal envelope can refuse or fail even after parseable deltas."""
    status = _get(response, "status")
    if isinstance(status, str) and status != "completed":
        reason = incomplete_message(response) if status == "incomplete" else f"Responses status is {status}."
        raise IncompleteOutputException(last_completion=response, message=reason)
    output = _get(response, "output") or []
    if any(p for msg in _items(output, "message") for p in _items(_get(msg, "content"), "refusal")):
        raise IncompleteOutputException(last_completion=response, message="The model refused the Responses request.")
    return output


def _final_text(response: Any, output: list[Any]) -> str | None:
    for item in _items(reversed(output), "message"):
        if _get(item, "phase") == "commentary":
            response = None  # The SDK's aggregate includes commentary. Only trust individual final messages.
        elif text := "".join(_get(p, "text") or "" for p in _items(_get(item, "content"), "output_text")):
            return text
    aggregate = _get(response, "output_text")
    return aggregate if isinstance(aggregate, str) else None


def response_json(response: Any, tool: str | None = None, *, require_name: bool = False) -> str | None:
    """Select the requested call or last final message."""
    output = checked_output(response)
    if tool is not None and (arguments := _arguments(response, tool, require_name)):
        return arguments
    if _get(response, "choices"):
        return None
    text = _final_text(response, output)
    if not text and tool is None and any(_get(item, "type") in _CALLS for item in output):
        raise IncompleteOutputException(
            last_completion=response, message="A caller tool needs a result before extraction."
        )
    return text


@dataclass(slots=True)
class ResponsesStream:
    """Select one structured result. Native text extraction needs a successful terminal event."""

    target: ToolSlots | None
    text_only: bool
    require_complete: bool
    channels: dict[int, str | None] = field(default_factory=dict)
    selected: tuple[int, str] | None = None
    incomplete_response: Any = None
    completed: bool = False

    def feed(self, event: Any) -> tuple[str, ...]:
        """Only answer deltas reach the JSON parser. Terminal events may invalidate them."""
        kind = getattr(event, "type", None)
        match kind:
            case "response.output_text.delta" | "response.function_call_arguments.delta" if (
                not self.text_only or kind == "response.output_text.delta"
            ):
                return self._delta(event, kind)
            case "response.output_item.added":
                self._item(event)
            case "response.completed":
                checked_output(getattr(event, "response", None))
                self.completed = True
            case "response.incomplete":
                self.incomplete_response = event.response
            case "error" | "response.failed" | "response.refusal.delta" | "response.refusal.done":
                raise IncompleteOutputException(
                    last_completion=getattr(event, "response", event), message=f"Responses stream reported {kind}."
                )
        return ()

    def _item(self, event: Any) -> None:
        item, index = event.item, event.output_index
        kind = getattr(item, "type", None)
        foreign = self.target and kind == "function_call" and not self.target.accept(index, getattr(item, "name", None))
        if foreign or getattr(item, "phase", None) == "commentary":
            self.channels[index] = None
        elif kind is not None:
            self.channels.setdefault(index, _CHANNELS.get(kind))

    def _delta(self, event: Any, kind: str) -> tuple[str, ...]:
        index, delta = getattr(event, "output_index", None), getattr(event, "delta", None)
        if not delta or index is None or self.channels.get(index, kind) != kind:
            return ()
        # Bind the first usable fragment. Text and function arguments must never mix.
        channel = index, kind
        if channel == self.selected:
            return (delta,)
        if self.selected is not None:
            return ()
        if kind == "response.function_call_arguments.delta" and self.target and not self.target.accept(index, None):
            return ()
        self.selected = channel
        return (delta,)

    def finish(self) -> tuple[()]:
        if self.incomplete_response is not None and self.require_complete:
            raise IncompleteOutputException(
                last_completion=self.incomplete_response, message=incomplete_message(self.incomplete_response)
            )
        if self.target and self.selected is None:
            self.target.finish()
        if self.text_only and not all((self.completed, self.selected)):
            raise IncompleteOutputException(message="Responses stream ended without a completed text answer.")
        return ()
