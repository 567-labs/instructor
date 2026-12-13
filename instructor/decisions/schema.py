"""Translate Pydantic models to decision questions and validate answers."""

from __future__ import annotations

from collections.abc import Iterable
from enum import Enum, EnumMeta
from sys import float_info
from typing import Annotated, Any, Literal, NamedTuple, TypeGuard, TypeVar, get_args, get_origin

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError
from pydantic.fields import FieldInfo

from instructor.v2.core.protocols import Context, Payload, Validation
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


def _entry(value: Any, label: str = "Instructions and criteria") -> Any:
    """Snapshot structured inputs without coercing keys or allowing cycles or non-finite numbers."""
    if isinstance(value, str):
        return value
    if not isinstance(value, (dict, list)):
        raise ValueError(f"{label} must be strings, objects, or arrays")
    try:
        return _JSON.validate_python(value)
    except ValidationError:
        raise ValueError(f"{label} must contain JSON-compatible values") from None


def _render(value: JsonValue, context: Payload) -> JsonValue:
    match value:
        case str():
            return apply_template(value, context)
        case dict():
            return {k: _render(v, context) for k, v in value.items()}
        case list():
            return [_render(v, context) for v in value]
    return value


def _criterion(meaning: Any, examples: list[Any], *, score_name: str | None = None) -> Any:
    if score_name is not None and isinstance(meaning, Level):
        meaning, examples = meaning.meaning, meaning.examples + examples
    if meaning is not None:
        meaning = _entry(meaning)
    elif score_name is not None:
        raise ValueError(f"{score_name}: Score levels require a meaning")
    return {"meaning": meaning, "examples": list(map(str, examples))} if examples else meaning


def _annotation(hint: Any, seen: set, metadata: list[Any]) -> tuple[Any, Any, list[Any]]:
    """Unwrap named aliases, retaining annotations from the innermost type outward."""
    while (origin := get_origin(hint)) is Annotated or isinstance(hint, TYPE_ALIASES):
        if origin is Annotated:
            hint, *inner = get_args(hint)
            metadata = inner + metadata
            continue
        if hint in seen:
            raise ValueError("A decision alias cannot be recursive or repeated")
        seen.add(hint)
        hint = hint.__value__
    return hint, origin, metadata


def _inline_choice(origin: Any, metadata: list[Any]) -> Choice | None:
    if not metadata:
        return None
    choices = [item for item in metadata if isinstance(item, Choice)]
    if len(choices) != 1 or origin is not Literal:
        raise ValueError("Inline choices require Annotated[Literal[...], Choice(...)]")
    if choices[0].value is not None:
        raise ValueError("Choice(value=...) is only supported in Choices enums")
    return choices[0]


def _add_options(options: Payload, entries: Iterable[tuple[Any, Choice | Enum | None]]) -> None:
    for value, source in entries:
        if not isinstance(value, str) or not value or value in options:
            raise ValueError("Choice values must be unique nonempty strings")
        options[value] = None
        match source:
            case (Choice() as spec) | Choices(choice=spec) if spec:
                options[value] = _criterion(spec.description, spec.examples)


def _choice_options(annotation: Any, root: list[Choice]) -> tuple[Payload, str | None]:
    options: Payload = {}
    doc = None
    pending = [annotation]
    aliases = set()
    while pending:
        hint, origin, metadata = _annotation(pending.pop(), aliases, root)
        spec = _inline_choice(origin, metadata)
        match hint:
            case _ if origin is Literal:
                _add_options(options, ((value, spec) for value in get_args(hint)))
            case EnumMeta():
                doc = hint.__dict__.get("__doc__")
                _add_options(options, ((m.value, m) for m in hint.__members__.values()))
            case _ if origin in UNION_ORIGINS:
                root = []
                pending.extend(reversed(get_args(hint)))
            case _:
                raise ValueError("Expected a string Literal, enum, or union of inline choices")
    if not 1 <= len(options) <= 255:
        raise ValueError("A Choice must have between 1 and 255 options")
    return options, doc


def _examples(pairs: Iterable[tuple[Any, int]], size: int, kind: type[int], error: str) -> list[list[Any]]:
    """Partition examples by label. Score indexes and predicate booleans are distinct."""
    groups: list[list[Any]] = [[] for _ in range(size)]
    for example, index in pairs:
        if type(index) is not kind or not 0 <= index < size:
            raise ValueError(error)
        groups[index].append(example)
    return groups


def _probability(name: str, spec: Noul) -> Payload:
    meanings = spec.criteria
    if meanings is None:
        meanings = {"true": spec.when_true, "false": spec.when_false}
    elif spec.when_true is not None or spec.when_false is not None:
        raise ValueError(f"{name}: criteria cannot be combined with when_true or when_false")
    elif not isinstance(meanings, dict) or meanings.keys() - {"true", "false"}:
        raise ValueError(f"{name}: Noul criteria must contain only 'true' and 'false'")
    no, yes = _examples(spec.examples, 2, bool, f"{name}: Noul example labels must be booleans")
    return {
        key: criterion
        for key, group in (("true", yes), ("false", no))
        if (criterion := _criterion(meanings.get(key), group)) is not None
    }


def _number(value: object, low: float = -float_info.max, high: float = float_info.max) -> TypeGuard[int | float]:
    # Bounds also reject NaN and infinities without converting large ints to floats.
    return isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high


def _levels(name: str, spec: Score) -> list[Any]:
    if isinstance(spec.levels, str) or not 2 <= len(spec.levels) <= 10:
        raise ValueError(f"{name}: Score requires 2 to 10 levels")
    bounds = spec.scale
    if bounds is not None and (len(bounds) != 2 or not all(map(_number, bounds)) or bounds[0] >= bounds[1]):
        raise ValueError(f"{name}: scale bounds must be finite and increasing")
    groups = _examples(spec.examples, len(spec.levels), int, f"{name}: invalid Score example level index")
    return [_criterion(level, examples, score_name=name) for level, examples in zip(spec.levels, groups, strict=True)]


def build_questions(model: type[BaseModel], context: Payload) -> list[_Field]:
    return _prepare(model, context)[1]


def _prepare(model: type[BaseModel], context: Context, *, has_input: bool = False) -> tuple[Payload, list[_Field]]:
    if not is_model(model):
        raise TypeError("response_model must be a Pydantic BaseModel")
    reject_async_validators(model)
    if context is None and has_input:
        context = {}
    elif not isinstance(context, dict):
        raise TypeError("context must be a dictionary")
    context = _entry(context, "context")
    if not (fields := model.model_fields):
        raise ValueError("A decision model must contain at least one question")
    # Only Pydantic 2.11 and later honor validate_by_alias.
    aliases = not _ALIAS_OPTION or model.model_config.get("validate_by_alias") is not False
    return context, _questions(fields, aliases, context)


def _questions(fields: dict[str, FieldInfo], aliases: bool, context: Payload) -> list[_Field]:
    questions: dict[str, _Field] = {}
    for name, field in fields.items():
        key = field.validation_alias if aliases and field.validation_alias is not None else name
        match key:
            case str() if key not in questions:
                questions[key] = _question(name, key, field, context)
            case str():
                raise ValueError(f"{name}: validation aliases must be unique")
            case _:
                raise ValueError(f"{name}: complex validation aliases are not supported")
    return list(questions.values())


def _criteria(
    name: str, hint: Any, spec: Question | None, choices: list[Choice]
) -> tuple[_Kind, Payload | list[Any], str | None, tuple[float, float] | None]:
    if not isinstance(spec, (Noul, Score)):
        if len(choices) > 1:
            raise ValueError(f"{name}: use only one Choice annotation")
        return "choice", *_choice_options(hint, choices), None
    if choices:
        raise ValueError(f"{name}: Choice cannot be combined with {type(spec).__name__}")
    if hint is not float:
        raise ValueError(f"{name}: {type(spec).__name__} requires a float field")
    if isinstance(spec, Score):
        return "score", _levels(name, spec), None, spec.scale
    return "noul", _probability(name, spec), None, None


def _question(name: str, key: str, field: FieldInfo, context: Payload) -> _Field:
    hint, metadata = field.annotation, field.metadata
    if isinstance(hint, TYPE_ALIASES):
        hint, _, metadata = _annotation(hint, set(), metadata)
    specs = [m for m in metadata if isinstance(m, Question)]
    if len(specs) > 1:
        raise ValueError(f"{name}: use only one decision annotation")
    spec = next(iter(specs), None)
    kind, criteria, doc, scale = _criteria(name, hint, spec, [m for m in metadata if isinstance(m, Choice)])
    prompt = _entry(spec.instructions if spec else field.description or doc)
    if not prompt:
        raise ValueError("Decision questions require instructions")
    question: Payload = dict(type=kind, instructions=_render(prompt, context))
    if criteria:
        question["criteria"] = criteria
    return _Field(name, key, kind, question, scale)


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
    match field.kind:
        case "choice" if isinstance(value, str) and value in field.question["criteria"]:
            return value
        case "noul" if _number(value, 0, 1):
            return value
        case "score" if _number(value, 0, maximum := len(field.question["criteria"]) - 1):
            return value if field.scale is None else _interpolate(*field.scale, value / maximum)
    raise ValueError(f"{field.name}: invalid {field.kind} answer")


def parse_answers(model: type[T], fields: list[_Field], raw: Any, context: Payload, strict: bool) -> T:
    if not isinstance(raw, dict) or not isinstance(answers := raw.get("answers"), dict):
        raise ValueError("Decision response must contain an answers object")
    values = {field.input_name: _answer(field, answers.get(field.name)) for field in fields}
    return Validation(context, strict).decoded(model, values)
