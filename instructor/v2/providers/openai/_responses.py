"""Responses request and result formats, shared by SDK objects and batch JSON."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from instructor._types import Payload
from instructor.v2.core.errors import IncompleteOutputException
from instructor.v2.core.tools import field as _get
from instructor.v2.core.tools import named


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


def response_inputs(turns: Iterable[Any]) -> Iterator[Payload]:
    """Preserve native items and expand Chat tool turns using their original call IDs."""
    custom = set()
    for turn in turns:
        if not isinstance(turn, dict):
            turn = (
                dict(turn)
                if isinstance(turn, Mapping)
                else turn.model_dump(mode="json", by_alias=True, exclude_unset=True)
            )
        if "type" not in turn and turn.get("role") == "tool":
            ref, output = turn["tool_call_id"], turn["content"]
            kind = "custom_tool_call_output" if ref in custom else "function_call_output"
            if isinstance(output, list):
                output = [response_block(p) for p in output]
            yield dict(type=kind, call_id=ref, output=output)
        elif "type" not in turn and (calls := turn.get("tool_calls")):
            if turn.get("content"):
                yield {k: v for k, v in turn.items() if k != "tool_calls"}
            for call in calls:
                kind = call.get("type", "function")
                if kind == "custom":
                    custom.add(call["id"])
                yield dict(
                    type="custom_tool_call" if kind == "custom" else "function_call", call_id=call["id"], **call[kind]
                )
        else:
            yield turn


def response_tool(tool: Any) -> Any:
    if isinstance(tool, dict) and (kind := tool.get("type")) in ("function", "custom") and kind in tool:
        return {"type": kind, **tool[kind]}
    return tool


def incomplete_message(response: Any) -> str:
    reason = _get(_get(response, "incomplete_details"), "reason")
    suffix = "" if reason is None else f" due to {reason}"
    return f"The Responses API output is incomplete{suffix}."


def _arguments(calls: list[Any], tool: str | None) -> str | None:
    if tool is not None:
        for call in named(calls, tool):
            value = _get(call, "arguments")
            if not value or isinstance(value, str) and value.strip() in ("", "{}"):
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
    for item in output:
        if _get(item, "type") == "message" and any(
            _get(part, "type") == "refusal" for part in _get(item, "content") or ()
        ):
            raise IncompleteOutputException(
                last_completion=response, message="The model refused the Responses request."
            )
    return output


def response_json(response: Any, tool: str | None = None) -> str | None:
    """Select the requested call or last final message."""
    text = None
    calls = []
    caller_tool = commentary = False
    for item in checked_output(response):
        kind = _get(item, "type")
        if kind == "message":
            if _get(item, "phase") == "commentary":
                commentary = True
                continue
            parts = _get(item, "content") or ()
            text = "".join(_get(p, "text") or "" for p in parts if _get(p, "type") == "output_text") or text
        elif kind in ("function_call", "tool_call", "custom_tool_call"):
            caller_tool = True
            if kind != "custom_tool_call":
                calls.append(item)
    arguments = _arguments(calls, tool)
    if arguments or _get(response, "choices"):
        return arguments
    # SDK output_text includes commentary. Only trust the aggregate when it cannot mix phases.
    if not text and not commentary and isinstance(aggregate := _get(response, "output_text"), str):
        text = aggregate
    if not text and caller_tool and tool is None:
        raise IncompleteOutputException(
            last_completion=response, message="A caller tool needs a result before extraction."
        )
    return text
