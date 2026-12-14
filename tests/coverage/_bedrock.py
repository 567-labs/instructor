"""Offline Converse payloads shared by parsing, retry and truncation tests."""

from typing import Any

from pydantic import BaseModel


class Answer(BaseModel):
    answer: float


def response(*blocks: dict[str, Any]) -> dict[str, Any]:
    return {"output": {"message": {"role": "assistant", "content": list(blocks)}}}


def text_response(text: str) -> dict[str, Any]:
    return response({"text": text})


def tool_response(args: dict[str, Any], name: str = "Answer") -> dict[str, Any]:
    return response({"toolUse": {"toolUseId": "tool-123", "name": name, "input": args}})
