"""Message helpers owned by the v2 runtime."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from functools import lru_cache
from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal

from instructor.v2.core.errors import IncompleteOutputException, check_stop, malformed
from instructor.v2.core.mode import RESPONSES_MODES, Mode
from instructor.v2.core.protocols import Payload
from instructor.v2.core.tools import field as read_field

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageParam


ChatFamily = Literal["OpenAI", "Mistral", "xAI", "Writer", "Anthropic"]


@lru_cache(maxsize=16)
def _adapter(provider: str, feature: Literal["templating", "multimodal", "_responses"]) -> ModuleType:
    """Load the selected adapter on demand. Only module references are cached."""
    return import_module(f"instructor.v2.providers.{provider}.{feature}")


def optional_message(response: Any) -> Any:
    choices = getattr(response, "choices", None)
    return getattr(choices[0], "message", None) if choices else None


def first_message(response: Any, family: ChatFamily, mode: Mode) -> Any:
    """Never accept even a parseable object after a provider length limit."""
    choices = getattr(response, "choices", None)
    choice = choices[0] if choices else None
    message = getattr(choice, "message", None)
    completion = choice if family == "Anthropic" else response
    if check_stop(response, getattr(choice, "finish_reason", None), getattr(message, "refusal", None)):
        raise IncompleteOutputException(last_completion=completion)
    if message is not None:
        return message
    label = mode.name if family in ("Mistral", "Anthropic") else mode.value
    raise malformed(response, label, f"No {'message' if choices else 'choices'} in {family} response")


def text_from_content_blocks(blocks: list[Any]) -> str | None:
    """Join text fragments while leaving opaque provider blocks untouched."""
    parts = [
        text
        for block in blocks
        if read_field(block, "type") == "text" and isinstance(text := read_field(block, "text"), str)
    ]
    return "".join(parts) if parts else None


def message_text(content: Any) -> str:
    return (text_from_content_blocks(content) if isinstance(content, list) else content) or ""


def append_system_instruction(message: Payload, instruction: str) -> None:
    """Append to the first text part of a private copy, preserving other blocks."""
    content = message.get("content")
    if not isinstance(content, list):
        message["content"] = f"{content}\n\n{instruction}" if isinstance(content, str) and content else instruction
        return
    parts = (p for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
    if (part := next(parts, None)) is not None:
        part["text"] += f"\n\n{instruction}"
        return
    content.append({"type": "text", "text": instruction})


_HISTORY = ("messages", "contents", "chat_history")
_PLAIN = {"role", "content"}


def extract_messages(kwargs: Payload) -> Any:
    return next((kwargs[key] for key in _HISTORY if key in kwargs), [])


def copy_blocks(parts: list[Any]) -> list[Any]:
    return [part.copy() if isinstance(part, dict) else part for part in parts]


def copy_message(message: Payload) -> Payload:
    """Detach writable text blocks and preserve opaque SDK objects."""
    if not isinstance(message, dict):
        return message
    copied = message.copy()
    for field in ("content", "parts"):
        if isinstance(parts := copied.get(field), list):
            copied[field] = copy_blocks(parts)
    return copied


def copy_messages_for_mutation(messages: list[Payload]) -> list[Payload]:
    return list(map(copy_message, messages))


def json_correction(exception: Exception, attempt: Any) -> Payload:
    recall = "Recall the function correctly, fix the errors found in the following attempt:"
    return {"role": "user", "content": f"Validation Errors found:\n{exception}\n{recall}\n{attempt}"}


def tool_correction(exception: Exception, *, missing: bool = False) -> str:
    reason = "due to no tool invocation" if missing else "found"
    return f"Validation Error {reason}:\n{exception}\nRecall the function correctly, fix the errors"


def with_messages(kwargs: Payload, *messages: Any) -> Payload:
    """Append retry messages without writing to the caller's list."""
    return {**kwargs, "messages": [*kwargs.get("messages", ()), *messages]}


def _tool_replies(assistant: Payload, message: Any, text: str, tools: Iterable[Any] | None) -> list[Payload]:
    if isinstance(reasoning := getattr(message, "reasoning_content", None), str):
        assistant["reasoning_content"] = reasoning
    if not (calls := assistant.pop("tool_calls", ())):
        return []
    names = {read_field(read_field(tool, "function"), "name") for tool in tools or ()}
    selected = [c for c in calls if not names or c.get("function", {}).get("name") in names]
    if selected:
        assistant["tool_calls"] = selected
    return [{"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"], "content": text} for c in selected]


def replay_chat(kwargs: Payload, response: Any, text: str, *, tools: bool = False) -> Payload:
    """Replay complete calls with their results. A partial reply gets plain feedback."""
    feedback = {"role": "user", "content": text}
    if (message := optional_message(response)) is None:
        return with_messages(kwargs, feedback)
    try:
        assistant: Payload = dict(dump_message(message))
        if tools and (replies := _tool_replies(assistant, message, text, kwargs.get("tools"))):
            return with_messages(kwargs, assistant, *replies)
        assistant.pop("tool_calls", None)
    except (AttributeError, KeyError, TypeError):
        assistant = {"role": getattr(message, "role", "assistant"), "content": getattr(message, "content", "") or ""}
    return with_messages(kwargs, assistant, feedback)


def reask_tools(kwargs: Payload, response: Any, exception: Exception) -> Payload:
    return replay_chat(kwargs, response, tool_correction(exception), tools=True)


def isolate_retry_kwargs(kwargs: Payload) -> Payload:
    """Detach writable history and text blocks, keeping opaque SDK values intact."""
    isolated = dict(kwargs)
    for key in _HISTORY:
        if isinstance(turns := isolated.get(key), list):
            isolated[key] = copy_messages_for_mutation(turns)
    return isolated


def dump_message(message: ChatCompletionMessage) -> ChatCompletionMessageParam:
    content = message.content or ""
    reply: ChatCompletionMessageParam = {"role": message.role, "content": content}
    if getattr(message, "tool_calls", None) is not None:
        reply["tool_calls"] = message.model_dump()["tool_calls"]
    if getattr(message, "function_call", None) is None:
        return reply
    if not isinstance(content, str):
        content = "".join(
            part.get(kind, "")
            for part in content
            if isinstance(part, dict) and (kind := part.get("type")) in ("text", "refusal")
        )
    reply["content"] = content + json.dumps(message.model_dump()["function_call"])
    return reply


def merge_consecutive_messages(messages: list[Payload]) -> list[Payload]:
    """Merge adjacent plain turns only. Keep metadata-bearing turns separate."""
    flat = all(isinstance(m.get("content", ""), str) for m in messages)
    append = list.append if flat else _append_blocks
    groups: list[tuple[Payload, list[Any]]] = []
    previous, mergeable = None, False
    for message in messages:
        role = message.get("role", "user")
        plain = _PLAIN.issuperset(message)
        if role != previous or not mergeable or not plain:
            previous, mergeable, parts = role, plain, []
            groups.append((message, parts))
        append(parts, message.get("content", ""))
    return [dict(m, role=m.get("role", "user"), content="\n\n".join(parts) if flat else parts) for m, parts in groups]


def _append_blocks(parts: list[Any], value: Any) -> None:
    if isinstance(value, list):
        parts.extend(value)
    elif isinstance(value, str) or value is None:
        parts.append({"type": "text", "text": value or ""})
    else:
        parts.append(value)


def get_message_content(message: Mapping[str, object] | None) -> list[Any]:
    """Return new parts that a Gemini handler may mutate independently."""
    content = message.get("content") if message else None
    if isinstance(content, list):
        return content.copy() or [""]
    return ["" if content is None else content]


def with_instruction(
    messages: list[Payload], instruction: str, *, markdown: bool = False, merge: bool = False
) -> list[Payload]:
    messages = copy_messages_for_mutation(messages)
    if messages and messages[0].get("role") == "system":
        append_system_instruction(messages[0], instruction)
    else:
        messages.insert(0, {"role": "system", "content": instruction})
    if markdown:
        messages.append({"role": "user", "content": "Return the result in a single ```json codeblock."})
    return merge_consecutive_messages(messages) if merge else messages


def _convert_turn(message: Payload, mode: Mode, autodetect: bool) -> Payload:
    msg = message.copy()
    if msg["role"] == "assistant" and msg.get("content") is None and any(map(msg.get, ("tool_calls", "function_call"))):
        return msg
    content = msg["content"]
    if not content:
        msg["content"] = []
        return msg
    if isinstance(content, str) and not autodetect:
        return msg

    from instructor.v2.core.multimodal import _detect_content, convert_contents

    match content:
        case list() if autodetect:
            content = list(map(_detect_content, content))
        case _ if autodetect:
            content = _detect_content(content)
    msg["content"] = convert_contents(content, mode)
    return msg


def convert_messages(messages: Iterable[Payload], mode: Mode, autodetect_images: bool = False) -> list[Payload]:
    """Convert media on demand and preserve all provider metadata, including empty tool turns."""
    responses = mode in RESPONSES_MODES
    if responses:
        messages = _adapter("openai", "_responses").response_inputs(messages)
    converted = []
    for message in messages:
        if "type" not in message:
            message = _convert_turn(message, mode, autodetect_images)
        elif not responses and message["type"] not in {"audio", "image"}:
            raise ValueError(f"Unsupported message type: {message['type']}")
        converted.append(message)
    return converted
