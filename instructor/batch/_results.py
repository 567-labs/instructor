"""Offline batch decoding for the original and typed JSONL interfaces."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from contextlib import suppress
from itertools import islice
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic_core import PydanticUndefined, from_json

from instructor._types import Payload
from instructor.v2.core.errors import IncompleteOutputException, require_complete
from instructor.v2.core.tools import field, function_json, named

if TYPE_CHECKING:
    from pydantic import BaseModel, JsonValue

T = TypeVar("T", bound="BaseModel")
M = TypeVar("M")
_ROW_ERRORS = (KeyError, IndexError, AttributeError, TypeError, ValueError, RecursionError)
_LEGACY_ERRORS = (*_ROW_ERRORS, IncompleteOutputException)
_NO_RESULT = ("extraction_error", "Unknown error")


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
    msg = choice.get("message") or {}
    require_complete(data, choice.get("finish_reason"), msg.get("refusal"))
    if provider is not None:
        return _decode(msg["content"])
    match msg.get("content"):
        case str() as content if content.strip():
            return _decode(content)
    return _decode(function_json(data, msg["tool_calls"], target))


def _message_result(data: Payload, legacy: bool, target: str | None, missing: M) -> JsonValue | M:
    result = data["result"]
    default_type, text_limit, alias = ("succeeded", 1, target) if legacy else (None, None, None)
    if result.get("type", default_type) != "succeeded":
        return missing
    msg = result["message"]
    require_complete(data, msg.get("stop_reason"))
    blocks = msg["content"]
    tools = [block for block in blocks if block.get("type") == "tool_use"]
    # Typed batch requests declare extract_data. Old files may use the model name.
    calls = tools and (named(tools, "extract_data") or named(tools, alias, allow_unnamed=legacy))
    match calls:
        case [call] if (value := call.get("input")) is not None:
            return value
        case _ if tools:
            return missing
    texts = (block.get("text", "") for block in blocks if block.get("type") == "text")
    for text in islice(texts, text_limit):
        with suppress(json.JSONDecodeError):
            return _decode(text)
    return missing


def _extract(
    data: Payload, provider: str | None = None, target: str | None = None, missing: M | None = None
) -> JsonValue | M:
    """Return decoded JSON (including null) or the caller's marker for missing data."""
    errors = _LEGACY_ERRORS if provider is None else _ROW_ERRORS
    try:
        family = provider or ("openai" if "response" in data else "anthropic")
        match family:
            case "anthropic" if not (data.get("error") or data["result"].get("error")):
                return _message_result(data, provider is None, target, missing)
            case "openai" | "mistral" if not _chat_error(family, data):
                return _chat_result(data, provider, target)
    except errors:
        pass  # Missing envelopes and malformed output become per-row failures.
    return missing


def _row_usage(data: Payload, provider: str) -> Payload | None:
    parent, key = ("result", "message") if provider == "anthropic" else ("response", "body")
    usage = field(field(data.get(parent), key), "usage")
    return usage if isinstance(usage, dict) else None


def _missing_error(provider: str, data: Payload) -> tuple[str, str]:
    """Explain a rejected row even when the provider supplied no diagnostic."""
    if provider in ("openai", "mistral"):
        return _chat_error(provider, data) or _NO_RESULT
    result = data.get("result")
    match provider, data.get("error") or field(result, "error", {}):
        case "anthropic", {"error": dict() as details}:
            return _details(details, provider)
        case "anthropic", info if info or field(result, "type") in ("error", "errored"):
            return "anthropic_error", str(info)
    return _NO_RESULT


def _chat_error(provider: str, data: Payload) -> tuple[str, str] | None:
    response = data.get("response")
    error = data.get("error")
    if error is None:
        error = field(field(response, "body"), "error")
    match error:
        case dict():
            return _details(error, provider)
        case _ if error and (isinstance(error, str) or provider == "mistral"):
            return f"{provider}_error", str(error)
    status = field(response, "status_code")
    if isinstance(status, int) and not 200 <= status < 300:
        return f"{provider}_error", f"HTTP {status} error"
    return None


def _details(error: Payload, provider: str) -> tuple[str, str]:
    label = "OpenAI" if provider == "openai" else provider.title()
    kind = error.get("type") or error.get("code") or f"{provider}_error"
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
            value = cls._extract_structured_data(data, target=model.__name__, missing=PydanticUndefined)
            if value is not PydanticUndefined:
                # Legacy callers receive the complete row on any validation failure.
                with suppress(Exception):
                    successes.append(model.model_validate(value))
                    continue
            errors.append(data)
        return successes, errors

    _extract_structured_data = staticmethod(_extract)
