"""Small, provider-independent annotations for decision models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum, EnumMeta
from typing import Any, cast

_Text = str | dict[str, Any] | list[Any]


@dataclass(frozen=True, eq=False)
class Choice:
    description: _Text | None = None
    examples: list[Any] = field(default_factory=list)
    value: str | None = None


class _ChoicesMeta(EnumMeta):
    def __new__(metacls, name, bases, namespace, **kwargs):
        # Register final values through Enum itself. Rewriting a member afterward
        # desynchronizes lookup, membership and pickling on newer Python versions.
        wire = super().__prepare__(name, bases, **kwargs)
        for key, value in namespace.items():
            if isinstance(value, Choice):
                value = key.lower() if value.value is None else value.value
            wire[key] = value
        cls = super().__new__(metacls, name, bases, wire, **kwargs)
        for key, member in cast("type[Choices]", cls).__members__.items():
            spec = namespace[key]
            if not isinstance(spec, Choice):
                raise TypeError(f"{name}.{key} must be a Choice")
            if not isinstance(member.value, str) or not member.value or member.name != key:
                raise ValueError(f"{name}: choice values must be unique nonempty strings")
            member.choice = spec
        return cls


class Choices(Enum, metaclass=_ChoicesMeta):
    """Reusable choices. A member's value defaults to its lowercase name."""

    _value_: str
    choice: Choice


@dataclass(frozen=True)
class Question:
    instructions: _Text


@dataclass(frozen=True)
class Noul(Question):
    when_true: _Text | None = None
    when_false: _Text | None = None
    examples: list[tuple[Any, bool]] = field(default_factory=list)
    criteria: dict[str, Any] | None = None


@dataclass(frozen=True)
class Level:
    meaning: _Text
    examples: list[Any] = field(default_factory=list)


@dataclass(frozen=True)
class Score(Question):
    levels: Sequence[Level | _Text]
    scale: tuple[float, float] | None = None
    examples: list[tuple[Any, int]] = field(default_factory=list)
