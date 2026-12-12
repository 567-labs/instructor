"""Translate Pydantic models to decision questions and validate answers."""

from __future__ import annotations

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


def _choice_options(annotation: Any, root: list[Choice] | None = None) -> tuple[Payload, str | None]:
    options: Payload = {}
    doc = None
    pending: list[tuple[Any, list[Any]]] = [(annotation, root or [])]
    aliases = set()

    def add(value: object, spec: Choice | None = None) -> None:
        if not isinstance(value, str) or not value or value in options:
            raise ValueError("Choice values must be unique nonempty strings")
        options[value] = _with_examples(spec.description, spec.examples) if spec else None

    while pending:
        hint, metadata = pending.pop()
        hint, metadata = _annotation(hint, aliases, metadata)
        origin = get_origin(hint)
        spec = _inline_choice(origin, metadata) if metadata else None
        if origin is Literal:
            for value in get_args(hint):
                add(value, spec)
        elif origin in UNION_ORIGINS:
            pending.extend((member, []) for member in reversed(get_args(hint)))
        elif isinstance(hint, type) and issubclass(hint, Enum):
            doc = hint.__dict__.get("__doc__")
            for member in hint.__members__.values():
                add(member.value, member.choice if isinstance(member, Choices) else None)
        else:
            raise ValueError("Expected a string Literal, enum, or union of inline choices")
    if not 1 <= len(options) <= 255:
        raise ValueError("A Choice must have between 1 and 255 options")
    return options, doc


def _probability(name: str, spec: Noul) -> Payload:
    meanings = {"true": spec.when_true, "false": spec.when_false}
    if spec.criteria is not None:
        if spec.when_true is not None or spec.when_false is not None:
            raise ValueError(f"{name}: criteria cannot be combined with when_true or when_false")
        if not isinstance(spec.criteria, dict) or spec.criteria.keys() - meanings.keys():
            raise ValueError(f"{name}: Noul criteria must contain only 'true' and 'false'")
        meanings.update(spec.criteria)
    examples: dict[str, list[Any]] = {"true": [], "false": []}
    for example, label in spec.examples:
        if type(label) is not bool:
            raise ValueError(f"{name}: Noul example labels must be booleans")
        examples["true" if label else "false"].append(example)
    return {
        key: _with_examples(meaning, examples[key])
        for key, meaning in meanings.items()
        if meaning is not None or examples[key]
    }


def _number(value: object, low: float, high: float) -> TypeGuard[int | float]:
    # Bounds also reject NaN and infinities without converting large ints to floats.
    return isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high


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
    result = []
    for value, examples in zip(spec.levels, groups, strict=True):
        if isinstance(value, Level):
            value, examples = value.meaning, value.examples + examples
        if value is None:
            raise ValueError(f"{name}: Score levels require a meaning")
        result.append(_with_examples(value, examples))
    return result


def build_questions(model: type[BaseModel], context: Payload) -> list[_Field]:
    return _prepare(model, context)[1]


def _prepare(model: type[BaseModel], context: Context) -> tuple[Payload, list[_Field]]:
    if not is_model(model):
        raise TypeError("response_model must be a Pydantic BaseModel")
    reject_async_validators(model)
    if not isinstance(context, dict):
        raise TypeError("context must be a dictionary")
    context = _json_value(context, "context")
    if not model.model_fields:
        raise ValueError("A decision model must contain at least one question")

    # Only Pydantic 2.11 and later honor validate_by_alias.
    aliases = not _ALIAS_OPTION or model.model_config.get("validate_by_alias") is not False
    fields: dict[str, _Field] = {}
    for name, field in model.model_fields.items():
        key = field.validation_alias if aliases and field.validation_alias is not None else name
        if not isinstance(key, str):
            raise ValueError(f"{name}: complex validation aliases are not supported")
        if key in fields:
            raise ValueError(f"{name}: validation aliases must be unique")

        fields[key] = _question(name, key, field, context)
    return context, list(fields.values())


def _question(name: str, key: str, field: FieldInfo, context: Payload) -> _Field:
    hint, metadata = field.annotation, field.metadata
    if isinstance(hint, TYPE_ALIASES):
        hint, metadata = _annotation(hint, set(), metadata)
    specs = [m for m in metadata if isinstance(m, Question)]
    if len(specs) > 1:
        raise ValueError(f"{name}: use only one decision annotation")
    spec = specs[0] if specs else None
    choices = [m for m in metadata if isinstance(m, Choice)]
    kind: _Kind
    criteria: Payload | list[Any]
    scale = None
    if isinstance(spec, (Noul, Score)):
        label = type(spec).__name__
        if choices:
            raise ValueError(f"{name}: Choice cannot be combined with {label}")
        if hint is not float:
            raise ValueError(f"{name}: {label} requires a float field")
        instructions = spec.instructions
        if isinstance(spec, Score):
            kind, criteria, scale = "score", _levels(name, spec), spec.scale
        else:
            kind, criteria = "noul", _probability(name, spec)
    else:
        if len(choices) > 1:
            raise ValueError(f"{name}: use only one Choice annotation")
        criteria, doc = _choice_options(hint, choices)
        instructions = spec.instructions if spec else field.description or doc
        kind = "choice"
    prompt = _entry(instructions)
    if not prompt:
        raise ValueError("Decision questions require instructions")
    question: Payload = dict(type=kind, instructions=_render(prompt, context))
    if criteria:
        question["criteria"] = criteria
    return _Field(name, key, kind, question, scale)


def parse_answers(model: type[T], fields: list[_Field], raw: Any, context: Payload, strict: bool) -> T:
    if not isinstance(raw, dict) or not isinstance(raw.get("answers"), dict):
        raise ValueError("Decision response must contain an answers object")
    values = {}
    for field in fields:
        answer = raw["answers"].get(field.name)
        if not isinstance(answer, dict) or answer.get("type") != field.kind:
            raise ValueError(f"{field.name}: missing or mismatched decision answer")
        value = answer.get(field.kind)
        if field.kind == "choice":
            if not isinstance(value, str) or value not in field.question["criteria"]:
                raise ValueError(f"{field.name}: invalid choice answer")
        else:
            maximum = 1 if field.kind == "noul" else len(field.question["criteria"]) - 1
            if not _number(value, 0, maximum):
                raise ValueError(f"{field.name}: invalid {field.kind} answer")
            if field.scale is not None:
                low, high = field.scale
                ratio = value / maximum
                # Opposite signs can overflow high-low. For equal signs the
                # weighted sum can round backwards as the ratio increases.
                if low <= 0 <= high:
                    value = low * (1 - ratio) + high * ratio
                elif ratio == 1:
                    value = high
                else:
                    value = min(high, low + (high - low) * ratio)
        values[field.input_name] = value
    return model.model_validate_json(to_json(values), context=context, strict=strict)
