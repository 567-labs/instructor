"""Offline batch decoding for the original and typed JSONL interfaces."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic_core import from_json

from instructor._types import Payload
from instructor.v2.core.errors import IncompleteOutputException, check_refusal
from instructor.v2.core.tools import function_json, named

if TYPE_CHECKING:
    from pydantic import BaseModel, JsonValue

T = TypeVar("T", bound="BaseModel")


def _decode(text: str) -> Any:
    try:
        return from_json(text)
    except ValueError:
        # Preserve legacy JSONDecodeError diagnostics and escaped lone surrogates.
        return json.loads(text)


def _lines(rows: Iterable[str]) -> Iterator[str]:
    """Preserve malformed lines for diagnostics, including leading whitespace."""
    return (row.rstrip("\r\n") for row in rows if row.strip())


def _chat_result(data: Payload, provider: str | None, target: str | None) -> JsonValue:
    body = data["response"]["body"]
    if provider != "mistral" and "output" in body:
        from instructor.v2.providers.openai._responses import response_json

        return _decode(response_json(body, target) or "")
    choice = body["choices"][0]
    if choice.get("finish_reason") == "length":
        raise IncompleteOutputException(last_completion=data)
    msg = choice["message"]
    check_refusal(data, choice.get("finish_reason"), msg.get("refusal"))
    if provider is None and not isinstance(msg.get("content"), str):
        return _decode(function_json(data, msg["tool_calls"], target))
    return _decode(msg["content"])


def _message_result(data: Payload, legacy: bool, target: str | None) -> JsonValue:
    result = data["result"]
    if result.get("type", "succeeded" if legacy else None) != "succeeded":
        return None
    msg = result["message"]
    check_refusal(data, msg.get("stop_reason"))
    if msg.get("stop_reason") == "max_tokens":
        raise IncompleteOutputException(last_completion=data)
    blocks = msg["content"]
    tools = [block for block in blocks if block.get("type") == "tool_use"]
    if tools:
        # Typed batch requests declare extract_data. Old files may use the model name.
        calls = named(tools, "extract_data")
        if not calls and legacy:
            calls = named(tools, target)
        return calls[0].get("input") if len(calls) == 1 else None
    for block in blocks:
        if block.get("type") == "text":
            try:
                return _decode(block.get("text", ""))
            except json.JSONDecodeError:
                if legacy:
                    break
    return None


def _extract(data: Payload, provider: str | None = None, target: str | None = None) -> JsonValue:
    """BatchJob accepts legacy envelopes. Typed results distinguish incomplete output."""
    try:
        family = provider or ("openai" if "response" in data else "anthropic")
        if _error(family, data):
            return None
        if family in ("openai", "mistral"):
            return _chat_result(data, provider, target)
        if family == "anthropic":
            return _message_result(data, provider is None, target)
    except IncompleteOutputException:
        if provider is not None:
            raise
    except (KeyError, IndexError, AttributeError, TypeError, ValueError, RecursionError):
        pass  # Missing envelopes and malformed output become per-row failures.
    return None


def _object(value: Any) -> Payload:
    return value if isinstance(value, dict) else {}


def _row_usage(data: Payload, provider: str) -> Payload | None:
    parent, key = ("result", "message") if provider == "anthropic" else ("response", "body")
    usage = _object(_object(data.get(parent)).get(key)).get("usage")
    return usage if isinstance(usage, dict) else None


def _error(provider: str, data: Payload) -> tuple[str, str] | None:
    """Explicit errors take precedence over content, including partially filled rows."""
    error = data.get("error")
    if provider == "anthropic":
        result = _object(data.get("result"))
        info = error or result.get("error", {})
        if info or result.get("type") in ("error", "errored"):
            if isinstance(details := _object(info).get("error"), dict):
                return _details(details, "Anthropic")
            return "anthropic_error", str(info)
    elif provider in ("openai", "mistral"):
        response = _object(data.get("response"))
        if error is None:
            error = _object(response.get("body")).get("error")
        if isinstance(error, dict):
            return _details(error, "OpenAI" if provider == "openai" else "Mistral")
        if error and (isinstance(error, str) or provider == "mistral"):
            return f"{provider}_error", str(error)
        status = response.get("status_code")
        if isinstance(status, int) and not 200 <= status < 300:
            return f"{provider}_error", f"HTTP {status} error"
    return None


def _details(error: Payload, label: str) -> tuple[str, str]:
    kind = error.get("type") or error.get("code") or f"{label.lower()}_error"
    return str(kind), str(error.get("message") or f"Unknown {label} error")


class BatchJob:
    """Parse provider files without constructing an SDK client."""

    @classmethod
    def parse_from_file(cls, file_path: str, response_model: type[T]) -> tuple[list[T], list[Payload]]:
        with open(file_path, encoding="utf-8") as rows:
            return cls._parse(rows, response_model)

    @classmethod
    def parse_from_string(cls, content: str, response_model: type[T]) -> tuple[list[T], list[Payload]]:
        return cls._parse(content.split("\n"), response_model)

    @classmethod
    def _parse(cls, lines: Iterable[str], model: type[T]) -> tuple[list[T], list[Payload]]:
        successes, errors = [], []
        for line in _lines(lines):
            try:
                data = _decode(line)
            except (ValueError, RecursionError):
                errors.append({"error": "Failed to parse JSON", "raw_line": line})
                continue
            value = cls._extract_structured_data(data, target=model.__name__)
            if value is not None:
                try:
                    successes.append(model.model_validate(value))
                    continue
                except Exception:
                    pass  # Legacy callers receive the complete failed row.
            errors.append(data)
        return successes, errors

    _extract_structured_data = staticmethod(_extract)
