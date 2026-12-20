"""Strict validation of completed objects in ``Partial`` streaming.

Completed (sub)objects are parsed from JSON, so ``strict=True`` must apply
JSON-mode strictness: JSON strings are valid input for ``Enum``, ``date``,
``Decimal``, ``UUID``, ``tuple`` and ``set`` fields, while real type
mismatches (``"abc"`` for ``int``, ``1`` for ``str``) are still rejected.
"""

from __future__ import annotations

import datetime
import decimal
import enum
import json
import uuid
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from instructor.v2.dsl.partial import Partial, process_potential_object


class Priority(enum.Enum):
    LOW = "low"
    HIGH = "high"


class Ticket(BaseModel):
    title: str
    priority: Priority
    due: datetime.date
    cost: decimal.Decimal
    ref: uuid.UUID
    pair: tuple[int, int]
    tags: set[int]


class Order(BaseModel):
    items: list[Ticket]
    note: str


class Strict(BaseModel):
    count: int
    label: str


TICKET: dict[str, Any] = {
    "title": "Fix login",
    "priority": "high",
    "due": "2025-03-01",
    "cost": "1.5",
    "ref": "12345678-1234-5678-1234-567812345678",
    "pair": [1, 2],
    "tags": [3],
}


def _process(payload: str, model: type[BaseModel], **kwargs: Any) -> Any:
    partial_model = Partial[model]  # type: ignore[valid-type]
    return process_potential_object(
        payload, "trailing-strings", partial_model, **kwargs
    )


def _assert_ticket(ticket: Ticket) -> None:
    assert isinstance(ticket, Ticket)
    assert ticket.priority is Priority.HIGH
    assert ticket.due == datetime.date(2025, 3, 1)
    assert ticket.cost == decimal.Decimal("1.5")
    assert ticket.ref == uuid.UUID("12345678-1234-5678-1234-567812345678")
    assert ticket.pair == (1, 2)
    assert ticket.tags == {3}


@pytest.mark.parametrize("strict", [True, False, None])
def test_complete_root_accepts_json_typed_strings(strict: bool | None) -> None:
    result = _process(json.dumps(TICKET), Ticket, strict=strict)
    _assert_ticket(result)


@pytest.mark.parametrize("strict", [True, False, None])
def test_complete_nested_model_accepts_json_typed_strings(
    strict: bool | None,
) -> None:
    # Root is still incomplete (``note`` is being streamed), the item is complete.
    payload = '{"items": [' + json.dumps(TICKET) + '], "note": "hel'
    result = _process(payload, Order, strict=strict)
    assert result.note == "hel"
    _assert_ticket(result.items[0])


def test_complete_root_strict_still_rejects_type_mismatch() -> None:
    with pytest.raises(ValidationError):
        _process('{"count": "abc", "label": "x"}', Strict, strict=True)
    with pytest.raises(ValidationError):
        _process('{"count": 1, "label": 1}', Strict, strict=True)


def test_complete_nested_strict_still_rejects_type_mismatch() -> None:
    class Outer(BaseModel):
        inner: Strict
        note: str

    with pytest.raises(ValidationError):
        _process(
            '{"inner": {"count": "abc", "label": "x"}, "note": "h', Outer, strict=True
        )
    with pytest.raises(ValidationError):
        _process('{"inner": {"count": 1, "label": 1}, "note": "h', Outer, strict=True)


def test_non_strict_coercion_is_unchanged() -> None:
    result = _process('{"count": "5", "label": "x"}', Strict, strict=False)
    assert result.count == 5
    assert result.label == "x"


def test_validation_context_is_forwarded() -> None:
    from pydantic import ValidationInfo, field_validator

    class Ctx(BaseModel):
        name: str

        @field_validator("name")
        @classmethod
        def _uses_context(cls, value: str, info: ValidationInfo) -> str:
            assert info.context == {"suffix": "!"}
            return value + info.context["suffix"]

    result = _process('{"name": "a"}', Ctx, context={"suffix": "!"}, strict=True)
    assert result.name == "a!"
