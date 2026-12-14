"""SDK-validated Anthropic responses for offline tests."""

from importlib import import_module
from typing import Any, Literal

from anthropic import DefaultHttpxClient
from anthropic.types import Message, ToolUseBlock, Usage

# Match the installed SDK even when both httpx and httpx2 are installed.
sdk_httpx = import_module(DefaultHttpxClient.__base__.__module__.split(".")[0])


def message(
    *content: Any,
    usage: Usage | None = None,
    stop_reason: Literal["end_turn", "max_tokens", "stop_sequence", "tool_use", "pause_turn", "refusal"] = "end_turn",
) -> Message:
    return Message(
        id="msg_local",
        content=list(content),
        model="claude-sonnet-4-20250514",
        role="assistant",
        stop_reason=stop_reason,
        stop_sequence=None,
        type="message",
        usage=usage or Usage(input_tokens=11, output_tokens=7),
    )


def tool(name: str, value: dict[str, Any], tool_id: str = "toolu_local") -> ToolUseBlock:
    return ToolUseBlock(id=tool_id, input=value, name=name, type="tool_use")
