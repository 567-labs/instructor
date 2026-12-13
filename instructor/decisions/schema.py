"""Translate Pydantic models to decision questions and validate answers."""

from __future__ import annotations

from collections.abc import Iterator
from enum import Enum
from sys import float_info
from typing import Annotated, Any, Literal, NamedTuple, TypeGuard, TypeVar, get_args, get_origin

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError
from pydantic.fields import FieldInfo
from pydantic_core import to_json

from instructor.v2.core.protocols import Context, Payload
from instructor.v2.core.templating import apply_template
from instructor.v2.core.utils import TYPE_ALIASES, UNION_ORIGINS, is_model, reject_async_validators

from .types import Choice, Choices, Level, Noul, Question, Score

_Kind = Literal["choice", "noul", "score"]
T = TypeVar("T", bound=BaseModel)


class _Field(NamedTuple):
    name: str
    input_name: str
    kind: _Kind
    question: Payload
    scale: tuple[float, float] | None = None


_ALIAS_OPTION = "validate_by_alias" in ConfigDict.__annotations__
_JSON = TypeAdapter(JsonValue, config=ConfigDict(strict=True, allow_inf_nan=False))


def _json_value(value: Any, label: str) -> Any:
    """Validate and snapshot JSON trees, rejecting cycles, non-string keys and non-finite numbers."""
    try:
        return _JSON.validate_python(value)
    except ValidationError:
        raise ValueError(f"{label} must contain JSON-compatible values") from None


def _entry(value: Any) -> Any:
    if not isinstance(value, (str, dict, list)):
        raise ValueError("Instructions and criteria must be strings, objects, or arrays")
    return value if isinstance(value, str) else _json_value(value, "Instructions and criteria")


def _render(value: JsonValue, context: Payload) -> JsonValue:
    if isinstance(value, str):
        return apply_template(value, context)
    if isinstance(value, dict):
        return {k: _render(v, context) for k, v in value.items()}
    if isinstance(value, list):
        return [_render(v, context) for v in value]
    return value


def _with_examples(meaning: Any, examples: list[Any]) -> Any:
    meaning = _entry(meaning) if meaning is not None else None
    return {"meaning": meaning, "examples": list(map(str, examples))} if examples else meaning


def _annotation(hint: Any, seen: set, metadata: list[Any]) -> tuple[Any, list[Any]]:
    """Unwrap named aliases, retaining annotations from the innermost type outward."""
    while True:
        if isinstance(hint, TYPE_ALIASES):
            if hint in seen:
                raise ValueError("A decision alias cannot be recursive or repeated")
            seen.add(hint)
            hint = hint.__value__
        elif get_origin(hint) is Annotated:
            hint, *inner = get_args(hint)
            metadata = inner + metadata
        else:
            return hint, metadata


def _inline_choice(origin: Any, metadata: list[Any]) -> Choice:
    choices = [item for item in metadata if isinstance(item, Choice)]
    if len(choices) != 1 or origin is not Literal:
        raise ValueError("Inline choices require Annotated[Literal[...], Choice(...)]")
    if choices[0].value is not None:
        raise ValueError("Choice(value=...) is only supported in Choices enums")
    return choices[0]


def _add_options(options: Payload, entries: Iterator[tuple[Any, Choice | None]]) -> None:
    for value, spec in entries:
        if not isinstance(value, str) or not value or value in options:
            raise ValueError("Choice values must be unique nonempty strings")
        options[value] = _with_examples(spec.description, spec.examples) if spec else None


def _choice_options(annotation: Any, root: list[Choice] | None = None) -> tuple[Payload, str | None]:
    options: Payload = {}
    doc = None
    pending: list[tuple[Any, list[Any]]] = [(annotation, root or [])]
    aliases = set()
    while pending:
        hint, metadata = pending.pop()
        hint, metadata = _annotation(hint, aliases, metadata)
        origin = get_origin(hint)
        spec = _inline_choice(origin, metadata) if metadata else None
        if origin is Literal:
            _add_options(options, ((value, spec) for value in get_args(hint)))
        elif origin in UNION_ORIGINS:
            pending.extend((member, []) for member in reversed(get_args(hint)))
        elif isinstance(hint, type) and issubclass(hint, Enum):
            doc = hint.__dict__.get("__doc__")
            members = hint.__members__.values()
            _add_options(options, ((m.value, m.choice if isinstance(m, Choices) else None) for m in members))
        else:
            raise ValueError("Expected a string Literal, enum, or union of inline choices")
    if not 1 <= len(options) <= 255:
        raise ValueError("A Choice must have between 1 and 255 options")
    return options, doc


def _probability(name: str, spec: Noul) -> Payload:
    examples: dict[str, list[Any]] = {"true": [], "false": []}
    meanings = spec.criteria
    if meanings is None:
        meanings = {"true": spec.when_true, "false": spec.when_false}
    elif spec.when_true is not None or spec.when_false is not None:
        raise ValueError(f"{name}: criteria cannot be combined with when_true or when_false")
    elif not isinstance(meanings, dict) or meanings.keys() - examples.keys():
        raise ValueError(f"{name}: Noul criteria must contain only 'true' and 'false'")
    for example, label in spec.examples:
        if type(label) is not bool:
            raise ValueError(f"{name}: Noul example labels must be booleans")
        examples["true" if label else "false"].append(example)
    return {
        key: _with_examples(meaning, group)
        for key, group in examples.items()
        if (meaning := meanings.get(key)) is not None or group
    }


def _number(value: object, low: float, high: float) -> TypeGuard[int | float]:
    # Bounds also reject NaN and infinities without converting large ints to floats.
    return isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high


def _level(name: str, value: Any, examples: list[Any]) -> Any:
    if isinstance(value, Level):
        value, examples = value.meaning, value.examples + examples
    if value is None:
        raise ValueError(f"{name}: Score levels require a meaning")
    return _with_examples(value, examples)


def _levels(name: str, spec: Score) -> list[Any]:
    if isinstance(spec.levels, str) or not 2 <= len(spec.levels) <= 10:
        raise ValueError(f"{name}: Score requires 2 to 10 levels")
    bounds = spec.scale
    if bounds is not None and (
        len(bounds) != 2
        or not all(_number(v, -float_info.max, float_info.max) for v in bounds)
        or bounds[0] >= bounds[1]
    ):
        raise ValueError(f"{name}: scale bounds must be finite and increasing")
    groups: list[list[Any]] = [[] for _ in spec.levels]
    for example, index in spec.examples:
        if type(index) is not int or not 0 <= index < len(groups):
            raise ValueError(f"{name}: invalid Score example level index")
        groups[index].append(example)
    return [_level(name, level, examples) for level, examples in zip(spec.levels, groups, strict=True)]


def build_questions(model: type[BaseModel], context: Payload) -> list[_Field]:
    return _prepare(model, context)[1]


def _prepare(model: type[BaseModel], context: Context) -> tuple[Payload, list[_Field]]:
    if not is_model(model):
        raise TypeError("response_model must be a Pydantic BaseModel")
    reject_async_validators(model)
    if not isinstance(context, dict):
        raise TypeError("context must be a dictionary")
    context = _json_value(context, "context")
    return context, list(_questions(model, context))


def _questions(model: type[BaseModel], context: Payload) -> Iterator[_Field]:
    if not model.model_fields:
        raise ValueError("A decision model must contain at least one question")

    # Only Pydantic 2.11 and later honor validate_by_alias.
    aliases = not _ALIAS_OPTION or model.model_config.get("validate_by_alias") is not False
    keys: set[str] = set()
    for name, field in model.model_fields.items():
        key = field.validation_alias if aliases and field.validation_alias is not None else name
        if not isinstance(key, str):
            raise ValueError(f"{name}: complex validation aliases are not supported")
        if key in keys:
            raise ValueError(f"{name}: validation aliases must be unique")
        keys.add(key)
        yield _question(name, key, field, context)


def _criteria(
    name: str, hint: Any, spec: Question | None, choices: list[Choice]
) -> tuple[_Kind, Payload | list[Any], str | None]:
    if not isinstance(spec, (Noul, Score)):
        if len(choices) > 1:
            raise ValueError(f"{name}: use only one Choice annotation")
        return "choice", *_choice_options(hint, choices)
    if choices:
        raise ValueError(f"{name}: Choice cannot be combined with {type(spec).__name__}")
    if hint is not float:
        raise ValueError(f"{name}: {type(spec).__name__} requires a float field")
    if isinstance(spec, Score):
        return "score", _levels(name, spec), None
    return "noul", _probability(name, spec), None


def _question(name: str, key: str, field: FieldInfo, context: Payload) -> _Field:
    hint, metadata = field.annotation, field.metadata
    if isinstance(hint, TYPE_ALIASES):
        hint, metadata = _annotation(hint, set(), metadata)
    specs = [m for m in metadata if isinstance(m, Question)]
    if len(specs) > 1:
        raise ValueError(f"{name}: use only one decision annotation")
    spec = specs[0] if specs else None
    kind, criteria, doc = _criteria(name, hint, spec, [m for m in metadata if isinstance(m, Choice)])
    prompt = _entry(spec.instructions if spec else field.description or doc)
    if not prompt:
        raise ValueError("Decision questions require instructions")
    question: Payload = dict(type=kind, instructions=_render(prompt, context))
    if criteria:
        question["criteria"] = criteria
    return _Field(name, key, kind, question, spec.scale if isinstance(spec, Score) else None)


def _interpolate(low: float, high: float, ratio: float) -> float:
    # Opposite signs can overflow high-low. For equal signs the weighted sum
    # can round backwards as the ratio increases.
    if low <= 0 <= high:
        return low * (1 - ratio) + high * ratio
    return high if ratio == 1 else min(high, low + (high - low) * ratio)


def _answer(field: _Field, answer: Any) -> str | int | float:
    if not isinstance(answer, dict) or answer.get("type") != field.kind:
        raise ValueError(f"{field.name}: missing or mismatched decision answer")
    value = answer.get(field.kind)
    if field.kind == "choice":
        if not isinstance(value, str) or value not in field.question["criteria"]:
            raise ValueError(f"{field.name}: invalid choice answer")
        return value
    maximum = 1 if field.kind == "noul" else len(field.question["criteria"]) - 1
    if not _number(value, 0, maximum):
        raise ValueError(f"{field.name}: invalid {field.kind} answer")
    return value if field.scale is None else _interpolate(*field.scale, value / maximum)


def parse_answers(model: type[T], fields: list[_Field], raw: Any, context: Payload, strict: bool) -> T:
    if not isinstance(raw, dict) or not isinstance(raw.get("answers"), dict):
        raise ValueError("Decision response must contain an answers object")
    values = {field.input_name: _answer(field, raw["answers"].get(field.name)) for field in fields}
    return model.model_validate_json(to_json(values), context=context, strict=strict)
