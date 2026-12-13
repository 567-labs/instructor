"""Translate the shared decision contract to OpenAI's Decisions wire format."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

from instructor.v2.core.protocols import Payload

from .schema import _Field

DecisionInput = str | Iterable[Mapping[str, Any]]


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _wire_type(field: _Field) -> str:
    return "predicate" if field.kind == "noul" else field.kind


def _question(field: _Field) -> Payload:
    source = field.question
    question: Payload = {"name": field.name, "type": _wire_type(field), "instructions": _text(source["instructions"])}
    if field.kind == "choice":
        question["choices"] = [
            {"value": value} if meaning is None else {"value": value, "description": _text(meaning)}
            for value, meaning in source["criteria"].items()
        ]
    elif field.kind == "score":
        question["levels"] = [
            {"label": str(index), "description": _text(meaning)} for index, meaning in enumerate(source["criteria"])
        ]
    elif "criteria" in source:
        # OpenAI predicates have no separate criteria field.
        question["instructions"] += "\nCriteria: " + _text(source["criteria"])
    return question


def request_body(
    model: str, fields: list[_Field], context: Payload, native_input: DecisionInput | None = None
) -> Payload:
    questions = [_question(field) for field in fields]
    if native_input is None:
        native_input = _text(context)
    evidence = native_input if isinstance(native_input, str) else [dict(item) for item in native_input]
    return {"model": model, "input": evidence, "questions": questions}


def _answer(field: _Field, answer: Any) -> Payload:
    if not isinstance(answer, dict) or answer.get("name") != field.name:
        raise ValueError(f"{field.name}: missing or mismatched OpenAI answer name")
    if answer.get("type") == "refusal":
        raise ValueError(f"{field.name}: OpenAI refused the decision question")
    if answer.get("type") != _wire_type(field):
        raise ValueError(f"{field.name}: mismatched OpenAI decision answer type")
    key = "probability" if field.kind == "noul" else field.kind
    return {"type": field.kind, field.kind: answer.get(key)}


def answer_envelope(fields: list[_Field], raw: Any) -> Payload:
    if not isinstance(raw, dict) or not isinstance(raw.get("answers"), list):
        raise ValueError("OpenAI decision response must contain an answers array")
    answers = raw["answers"]
    if len(answers) != len(fields):
        raise ValueError("OpenAI decision answer count does not match questions")
    return {"answers": {field.name: _answer(field, answer) for field, answer in zip(fields, answers, strict=True)}}
