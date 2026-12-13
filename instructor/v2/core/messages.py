"""Message helpers owned by the v2 runtime."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, Literal

from instructor.v2.core.errors import IncompleteOutputException, check_stop, malformed
from instructor.v2.core.mode import RESPONSES_MODES, Mode
from instructor.v2.core.protocols import Payload
from instructor.v2.core.tools import field as read_field

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageParam


ChatFamily = Literal["OpenAI", "Mistral", "xAI", "Writer", "Anthropic"]


def optional_message(response: Any) -> Any:
    choices = getattr(response, "choices", None)
    return getattr(choices[0], "message", None) if choices else None


def first_message(response: Any, family: ChatFamily, mode: Mode) -> Any:
    """Never accept even a parseable object after a provider length limit."""
    choices = getattr(response, "choices", None)
    choice = choices[0] if choices else None
    message = getattr(choice, "message", None)
    if check_stop(response, getattr(choice, "finish_reason", None), getattr(message, "refusal", None)):
        raise IncompleteOutputException(last_completion=choice if family == "Anthropic" else response)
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
    for part in content:
        if isinstance(part, dict) and isinstance(part.get("text"), str):
            part["text"] += f"\n\n{instruction}"
            return
    content.append({"type": "text", "text": instruction})


_HISTORY = ("messages", "contents", "chat_history")


def extract_messages(kwargs: Payload) -> Any:
    return next((kwargs[key] for key in _HISTORY if key in kwargs), [])


def copy_blocks(parts: list[Any]) -> list[Any]:
    return [part.copy() if isinstance(part, dict) else part for part in parts]


def copy_message(message: Payload) -> Payload:
    """Detach writable text blocks and preserve opaque SDK objects."""
    copied = message.copy()
    for field in ("content", "parts"):
        if isinstance(parts := copied.get(field), list):
            copied[field] = copy_blocks(parts)
    return copied


def copy_messages_for_mutation(messages: list[Payload]) -> list[Payload]:
    return [copy_message(m) if isinstance(m, dict) else m for m in messages]


def json_correction(exception: Exception, attempt: Any) -> Payload:
    recall = "Recall the function correctly, fix the errors found in the following attempt:"
    return {"role": "user", "content": f"Validation Errors found:\n{exception}\n{recall}\n{attempt}"}


def tool_correction(exception: Exception, *, missing: bool = False) -> str:
    reason = "due to no tool invocation" if missing else "found"
    return f"Validation Error {reason}:\n{exception}\nRecall the function correctly, fix the errors"


def with_messages(kwargs: Payload, *messages: Any) -> Payload:
    """Append retry messages without writing to the caller's list."""
    return {**kwargs, "messages": [*kwargs.get("messages", ()), *messages]}


def replay_chat(kwargs: Payload, response: Any, text: str, *, tools: bool = False) -> Payload:
    """Replay complete calls with their results. A partial reply gets plain feedback."""
    feedback = {"role": "user", "content": text}
    if (message := optional_message(response)) is None:
        return with_messages(kwargs, feedback)
    try:
        assistant: Payload = dict(dump_message(message))
        if tools and isinstance(reasoning := getattr(message, "reasoning_content", None), str):
            assistant["reasoning_content"] = reasoning
        calls = assistant.pop("tool_calls", ())
        if tools and calls:
            names = {read_field(read_field(tool, "function"), "name") for tool in kwargs.get("tools") or ()}
            selected = [c for c in calls if not names or c.get("function", {}).get("name") in names]
            if selected:
                assistant["tool_calls"] = selected
                replies = [
                    {"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"], "content": text}
                    for c in selected
                ]
                return with_messages(kwargs, assistant, *replies)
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
    if getattr(message, "function_call", None) is not None:
        if not isinstance(content, str):
            content = "".join(
                part.get(kind, "")
                for part in content
                if isinstance(part, dict) and (kind := part.get("type")) in ("text", "refusal")
            )
        reply["content"] = content + json.dumps(message.model_dump()["function_call"])
    return reply


def merge_consecutive_messages(messages: list[Payload]) -> list[Payload]:
    """Join adjacent plain turns without crossing tool or metadata boundaries."""
    flat = all(isinstance(m.get("content", ""), str) for m in messages)
    turns: list[Payload] = []
    can_merge = False
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        if not flat and (isinstance(content, str) or content is None):
            content = {"type": "text", "text": content or ""}
        parts = content if isinstance(content, list) else [content]
        plain = message.keys() <= {"role", "content"}
        if can_merge and plain and turns[-1]["role"] == role:
            turns[-1]["content"].extend(parts)
        else:
            turns.append(dict(message, role=role, content=list(parts)))
        can_merge = plain
    if flat:
        for turn in turns:
            turn["content"] = "\n\n".join(turn["content"])
    return turns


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


def _convert_content(content: Any, mode: Mode, autodetect: bool) -> str | list[Payload]:
    if not content:
        return []
    if isinstance(content, str) and not autodetect:
        return content

    from instructor.v2.core.multimodal import _detect_content, convert_contents

    if autodetect:
        content = [_detect_content(item) for item in content] if isinstance(content, list) else _detect_content(content)
    return convert_contents(content, mode)


def convert_messages(messages: Iterable[Payload], mode: Mode, autodetect_images: bool = False) -> list[Payload]:
    """Convert media on demand and preserve all provider metadata, including empty tool turns."""
    responses = mode in RESPONSES_MODES
    if responses:
        from instructor.v2.providers.openai._responses import response_inputs

        messages = response_inputs(messages)
    converted = []
    for message in messages:
        if "type" in message:
            if not responses and message["type"] not in {"audio", "image"}:
                raise ValueError(f"Unsupported message type: {message['type']}")
            converted.append(message)
            continue
        turn = message.copy()
        converted.append(turn)
        if (
            turn["role"] == "assistant"
            and turn.get("content") is None
            and (turn.get("tool_calls") or turn.get("function_call"))
        ):
            continue
        turn["content"] = _convert_content(turn["content"], mode, autodetect_images)
    return converted
