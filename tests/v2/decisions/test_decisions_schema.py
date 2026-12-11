from __future__ import annotations

import json
import typing
from copy import deepcopy
from enum import Enum
from math import inf, nan
from typing import Annotated, Any, Literal, Union, cast

import pytest
from hypothesis import example, given, strategies as st
from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    create_model,
    field_validator,
)
from typing_extensions import TypeAliasType

from instructor.decisions import Choice, Choices, Level, Noul, Question, Score
from instructor.decisions.schema import build_questions, parse_answers


class Action(Choices):
    """Select an action for {{ item }}."""

    ALLOW = Choice(description={"rule": ["Safe"]}, examples=["Hello", 3])
    REVIEW = Choice(value="manual", description="Review")


class PlainAction(str, Enum):
    ALLOW = "allow"
    REVIEW = "review"


def decision_model(annotation: Any, **field_options: Any) -> type[BaseModel]:
    return create_model("Decision", value=(annotation, Field(description="Decide", **field_options)))


def reply(kind: str, value: Any) -> dict[str, Any]:
    return {"answers": {"value": {"type": kind, kind: value}}}


def test_choices_enum_values_descriptions_examples_and_typed_results() -> None:
    class Model(BaseModel):
        value: Action

    fields = build_questions(Model, {"item": "message"})
    assert fields[0].question == {
        "type": "choice",
        "instructions": "Select an action for message.",
        "criteria": {"allow": {"meaning": {"rule": ["Safe"]}, "examples": ["Hello", "3"]}, "manual": "Review"},
    }
    assert Action("manual") is Action.REVIEW
    result = parse_answers(Model, fields, reply("choice", "manual"), {}, True)
    assert result.value is Action.REVIEW


@pytest.mark.parametrize(
    "annotation,criteria,value",
    [
        (Literal["yes", "no"], {"yes": None, "no": None}, "no"),
        (PlainAction, {"allow": None, "review": None}, PlainAction.REVIEW),
        (Annotated[Literal["yes", "no"], Choice(description=["A rule"])], {"yes": ["A rule"], "no": ["A rule"]}, "yes"),
        (
            Union[
                Annotated[Literal["yes"], Choice(description="Accept")],
                Annotated[Literal["no"], Choice(description="Reject", examples=[False])],
            ],
            {"yes": "Accept", "no": {"meaning": "Reject", "examples": ["False"]}},
            "no",
        ),
    ],
)
def test_choice_criteria_and_results(annotation, criteria, value):
    model = decision_model(annotation)
    assert build_questions(model, {})[0].question == {"type": "choice", "instructions": "Decide", "criteria": criteria}
    assert parse(model, "choice", value.value if isinstance(value, Enum) else value) == value


def test_question_overrides_field_description_and_nested_templates_do_not_mutate() -> None:
    instructions = {
        "question": "Choose for {{ item.name }}",
        "rules": ["{{ rule }}", {"fixed": 3.5, "enabled": True, "empty": None}],
    }
    context = {"item": {"name": "post", "confidence": 0.9}, "rule": "Be civil"}
    before = deepcopy((instructions, context))
    model = decision_model(Annotated[Literal["ok"], Question(instructions)])
    first = build_questions(model, context)
    assert first[0].question["instructions"] == {
        "question": "Choose for post",
        "rules": ["Be civil", {"fixed": 3.5, "enabled": True, "empty": None}],
    }
    assert json.loads(json.dumps(first[0].question)) == first[0].question
    first[0].question["instructions"]["rules"].append("changed")
    assert (instructions, context) == before
    assert build_questions(model, {**context, "rule": "Be fair"})[0].question["instructions"]["rules"][0] == "Be fair"


@given(st.lists(st.integers(), max_size=5))
@example([])
def test_examples_are_grouped_in_order_and_each_answer_has_independent_criteria(examples):
    meaning = {"rules": ["Original"]}
    flag = Noul("Flag {{ item }}?", when_true=meaning, examples=[("good", False), *((v, True) for v in examples)])
    rating = Score("Rate {{ item }}", [Level(meaning, examples=examples), "High"], examples=[("extra", 0), (3, 1)])
    action = Choice(description=meaning, examples=examples)
    model = create_model(
        "Ratings",
        flag=(Annotated[float, flag], ...),
        rating=(Annotated[float, rating], ...),
        action=(Annotated[Literal["ok"], action], Field(description="Decide")),
    )
    original = deepcopy((flag, rating, vars(action)))
    context = {"item": "post"}
    fields = build_questions(model, context)
    assert [f.question["instructions"] for f in fields] == ["Flag post?", "Rate post", "Decide"]
    probability, levels, choices = [f.question["criteria"] for f in fields]
    labels = list(map(str, examples))
    assert probability["false"] == {"meaning": None, "examples": ["good"]}
    assert levels[1] == {"meaning": "High", "examples": ["3"]}
    for entry, expected in ((probability["true"], labels), (levels[0], [*labels, "extra"]), (choices["ok"], labels)):
        if expected:
            assert entry["examples"] == expected
            entry["examples"].append("changed")
            entry = entry["meaning"]
        assert entry == {"rules": ["Original"]}
        entry["rules"].append("changed")
    assert (flag, rating, vars(action)) == original
    assert build_questions(model, context) != fields


def parse(model, kind, value, *, strict=True):
    raw = reply(kind, value)
    result = parse_answers(model, build_questions(model, {}), raw, {}, strict)
    assert raw == reply(kind, value)
    return result.model_dump()["value"]


@given(st.integers(2, 10), st.floats(0, 1))
@example(3, 0.75)
def test_probabilities_and_scores_round_trip(count, ratio):
    levels = list(map(str, range(count)))
    wire = ratio * (count - 1)
    assert parse(decision_model(Annotated[float, Noul("Flag?")]), "noul", ratio) == ratio
    for scale in (None, (-10.0, 10.0)):
        model = decision_model(Annotated[float, Score("Rate", levels, scale=scale)])
        expected = wire if scale is None else 20 * ratio - 10
        assert parse(model, "score", wire) == pytest.approx(expected)


@pytest.mark.parametrize("value", [True, False, None, "0.5", [], {}, -0.01, 10**400, 1.01, nan, inf, -inf])
def test_invalid_numeric_answers_even_when_pydantic_is_permissive(value):
    for kind, spec in (("noul", Noul("Flag?")), ("score", Score("Rate", ["Low", "High"]))):
        with pytest.raises(ValueError, match=f"invalid {kind} answer"):
            parse(decision_model(Annotated[float, spec]), kind, value, strict=False)


@pytest.mark.parametrize("value", [None, "", "unknown", 1, True, [], {}])
def test_undeclared_choices_never_coerce(value):
    with pytest.raises(ValueError, match="invalid choice answer"):
        parse(decision_model(Literal["ok"]), "choice", value, strict=False)


def test_missing_and_mismatched_answers_never_fall_back_to_model_defaults():
    model = decision_model(Literal["ok"], default="ok")
    fields = build_questions(model, {})
    for raw in (None, [], {}, {"answers": None}, {"answers": []}):
        with pytest.raises(ValueError, match="answers object"):
            parse_answers(model, fields, raw, {}, True)
    for answers in ({}, {"value": None}, {"value": []}, {"value": {"choice": "ok"}}, {"value": {"type": "score"}}):
        with pytest.raises(ValueError, match="missing or mismatched"):
            parse_answers(model, fields, {"answers": answers}, {}, True)


alias = st.none() | st.text(max_size=10)


@given(alias, alias, alias, st.booleans())
@example("wire", "", None, True)
@example("wire", "incoming", "outgoing", False)
def test_aliases_change_the_validation_input_but_never_the_question(name, incoming, outgoing, enable):
    """43409e26. Respect the effective validation alias, including an empty string."""
    config = ConfigDict(**{"validate_by_alias": enable, "validate_by_name": True})
    field = Field(description="Decide", alias=name, validation_alias=incoming, serialization_alias=outgoing)
    model = create_model("Aliased", __config__=config, value=(Literal["ok"], field))
    (question,) = build_questions(model, {})
    using_alias = enable or "validate_by_alias" not in ConfigDict.__annotations__
    key = incoming if incoming is not None else name
    assert question.input_name == (key if key is not None and using_alias else "value")
    assert question.name == "value" and parse(model, "choice", "ok") == "ok"
    with pytest.raises(ValueError, match="missing or mismatched"):
        parse_answers(model, [question], {"answers": {"other": {"type": "choice", "choice": "ok"}}}, {}, True)


def test_context_and_strictness_reach_real_pydantic_validation() -> None:
    class Model(BaseModel):
        value: Annotated[float, Noul("Flag?")]

        @field_validator("value", mode="before")
        @classmethod
        def apply_context(cls, value: float, info: ValidationInfo) -> str:
            if info.context is None or info.context.get("allow") is not True:
                raise ValueError("context must allow the decision")
            return str(value)

    fields = build_questions(Model, {})
    raw = reply("noul", 0.5)
    with pytest.raises(ValidationError, match="context must allow"):
        parse_answers(Model, fields, raw, {}, False)
    assert parse_answers(Model, fields, raw, {"allow": True}, False).value == 0.5
    with pytest.raises(ValidationError, match="valid number"):
        parse_answers(Model, fields, raw, {"allow": True}, True)


def invalid_specs():
    for scale in ((0, 10**400), (1, 1), (2, 1), (True, 2), (0, False), (0, inf), (nan, 1), ("0", 1), (0,), (0, 1, 2)):
        yield Annotated[float, Score("Rate", ["Low", "High"], scale=cast(Any, scale))], "finite and increasing"
    for index in (True, False, -1, 2, 0.5, "0"):
        yield (
            Annotated[float, Score("Rate", ["Low", "High"], examples=[("x", cast(Any, index))])],
            "invalid Score example",
        )
    for value in (None, 1, True, "", [], {}, {"bad": inf}, {1: "bad"}):
        yield Annotated[Literal["ok"], Question(cast(Any, value))], "Instructions and criteria|require instructions"
    for meaning in (1, True, {"bad": nan}, {1: "bad"}):
        yield Annotated[Literal["ok"], Choice(description=cast(Any, meaning))], "Instructions and criteria"


@pytest.mark.parametrize(
    "annotation,message",
    [
        *invalid_specs(),
        (Annotated[float, Noul("Flag"), Score("Rate", ["Low", "High"])], "only one decision annotation"),
        (Annotated[float, Noul("Flag"), Choice()], "Choice cannot be combined"),
        (Annotated[float, Score("Rate", ["Low", "High"]), Choice()], "Choice cannot be combined"),
        (Annotated[Literal["ok"], Choice(), Choice(description="Other")], "only one Choice annotation"),
        (Annotated[Literal["ok"], Question("First"), Question("Second")], "only one decision annotation"),
        (str, "Expected a string Literal"),
        (Literal[1], "unique nonempty strings"),
        (Literal[""], "unique nonempty strings"),
        (Union[Literal["ok"], None], "Expected a string Literal"),
        (Annotated[str, Choice()], "Inline choices require"),
        (Annotated[Literal["ok"], Choice(value="other")], "only supported in Choices enums"),
        (
            Union[
                Annotated[Literal["ok"], Choice(description="First")],
                Annotated[Literal["ok"], Choice(description="Second")],
            ],
            "unique nonempty strings",
        ),
        (Annotated[int, Noul("Flag")], "Noul requires a float field"),
        (Annotated[int, Score("Rate", ["Low", "High"])], "Score requires a float field"),
        (Annotated[float, Score("Rate", [])], "2 to 10 levels"),
        (Annotated[float, Score("Rate", "high")], "2 to 10 levels"),
        (Annotated[float, Score("Rate", ["Only"])], "2 to 10 levels"),
        (Annotated[float, Score("Rate", ["Level"] * 11)], "2 to 10 levels"),
        (Annotated[float, Score("Rate", [Level(cast(Any, None)), "High"])], "require a meaning"),
        (Annotated[float, Noul("Flag", examples=cast(Any, [("x", 1)]))], "labels must be booleans"),
        (Annotated[float, Noul("Flag", when_true="yes", criteria={"true": "yes"})], "criteria cannot be combined"),
        (Annotated[float, Noul("Flag", criteria={"unknown": "yes"})], "only 'true' and 'false'"),
    ],
)
def test_invalid_question_schemas_fail_before_parsing(annotation: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_questions(decision_model(annotation), {})


def test_context_must_be_losslessly_json_compatible():
    cyclic: dict[str, Any] = {}
    cyclic["next"] = [cyclic]
    model = decision_model(Literal["ok"])
    for context in (cyclic, {1: "bad"}, {"nested": [nan]}, {"nested": {1, 2}}, {"tuple": (1, 2)}, {"object": object()}):
        with pytest.raises(ValueError, match="context must contain JSON-compatible values"):
            build_questions(model, cast(Any, context))


def test_empty_model_invalid_model_and_non_dictionary_context_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least one question"):
        build_questions(create_model("Empty"), {})
    for invalid in (None, object, decision_model(Literal["ok"]).model_validate({"value": "ok"})):
        with pytest.raises(TypeError, match="Pydantic BaseModel"):
            build_questions(cast(Any, invalid), {})
    with pytest.raises(TypeError, match="context must be a dictionary"):
        build_questions(decision_model(Literal["ok"]), cast(Any, []))


@pytest.mark.parametrize("alias", [AliasPath("nested", "value"), AliasChoices("a", "b")])
def test_complex_validation_aliases_are_rejected(alias: Any) -> None:
    with pytest.raises(ValueError, match="complex validation aliases"):
        build_questions(decision_model(Literal["ok"], validation_alias=alias), {})


def test_colliding_validation_input_names_are_rejected() -> None:
    model = create_model(
        "Colliding",
        first=(Literal["ok"], Field(alias="same", description="First")),
        second=(Literal["ok"], Field(validation_alias="same", description="Second")),
    )
    with pytest.raises(ValueError, match="validation aliases must be unique"):
        build_questions(model, {})


@given(st.integers(1, 260))
@example(1)
@example(255)
@example(256)
def test_choice_count_and_order(count):
    options = tuple(map(str, range(count)))
    model = decision_model(cast(Any, Literal)[options])
    if count > 255:
        with pytest.raises(ValueError, match="between 1 and 255"):
            build_questions(model, {})
    else:
        (field,) = build_questions(model, {})
        assert tuple(field.question["criteria"].items()) == tuple((key, None) for key in options)


def test_enum_members_must_be_unique_nonempty_strings():
    for members in ({"A": 1}, {"A": "same", "B": "same"}, {}):
        with pytest.raises(ValueError, match="unique nonempty strings|between 1 and 255"):
            build_questions(decision_model(Enum("Invalid", members)), {})
    with pytest.raises(TypeError, match="must be a Choice"):
        Choices("Invalid", {"A": "plain"})
    label = Choice(value="same")
    for other in (label, *(Choice(value=cast(Any, v)) for v in ("same", "", False, 1))):
        with pytest.raises(ValueError, match="unique nonempty strings|duplicate values"):
            Choices("Invalid", {"A": label, "B": other})


def test_choices_support_named_aliases_without_changing_order():
    for new_alias in {TypeAliasType, getattr(typing, "TypeAliasType", TypeAliasType)}:
        colors = new_alias("Colors", Literal["red", "green"])
        named = new_alias("Named", colors)
        hint = Union[Annotated[named, Choice(description="primary")], Literal["other"]]
        model = decision_model(hint)
        items = build_questions(model, {})[0].question["criteria"].items()
        assert list(items) == [("red", "primary"), ("green", "primary"), ("other", None)]
        assert parse(model, "choice", "green") == "green"
        with pytest.raises(ValueError, match="recursive or repeated"):
            build_questions(decision_model(Union[named, colors]), {})


@given(st.integers(1, 5), st.floats(0, 1))
def test_named_decisions_have_the_same_meaning_as_inline_annotations(depth, ratio):
    for hint, kind, value in (
        (Annotated[float, Score("Rate", ["No", "Yes"], (0, 10))], "score", ratio),
        (Annotated[float, Noul("Flag?")], "noul", ratio),
        (Annotated[Literal["ok"], Question("Accept?"), Choice("Yes")], "choice", "ok"),
    ):
        inline = decision_model(hint)
        for i in range(depth):
            hint = cast(Any, TypeAliasType)(f"Alias{i}", hint)
        named = decision_model(hint)
        assert build_questions(named, {}) == build_questions(inline, {})
        assert parse(named, kind, value) == parse(inline, kind, value)


@given(st.integers(2, 10))
def test_example_attached_to_last_level_and_no_scores_above_it(count):
    last = count - 1
    labels = list(map(str, range(count)))
    model = decision_model(Annotated[float, Score("Rate", labels, examples=[("last", last)])])
    criteria = build_questions(model, {})[0].question["criteria"]
    assert criteria == [*labels[:-1], {"meaning": labels[-1], "examples": ["last"]}]
    assert parse(model, "score", last) == last
    with pytest.raises(ValueError, match="invalid score answer"):
        parse(model, "score", last + 0.01, strict=False)


def test_scaled_answers_still_obey_pydantic_field_constraints() -> None:
    model = decision_model(Annotated[float, Score("Rate", ["Low", "High"], scale=(0, 10))], ge=2, le=8)
    fields = build_questions(model, {})
    assert parse_answers(model, fields, reply("score", 0.5), {}, True).model_dump() == {"value": 5.0}
    for wire in (0, 1):
        with pytest.raises(ValidationError, match="less than or equal|greater than or equal"):
            parse_answers(model, fields, reply("score", wire), {}, False)


def test_async_validators_are_rejected_during_schema_building() -> None:
    from instructor.v2.validation.async_validators import async_field_validator

    class Model(BaseModel):
        value: Literal["ok"] = Field(description="Decide")

        @async_field_validator("value")
        async def validate_value(cls, value: str) -> str:
            return value

    with pytest.raises(ValueError, match="async validators are not supported"):
        build_questions(Model, {})


@given(value=st.text(min_size=1, max_size=40))
def test_choices_membership_uses_final_wire_values(value):
    # Enum keeps a second collection of values on Python 3.13 and later.
    import sys

    spec = Choice(value=value)

    class Labels(Choices):
        TAG = spec

    member = Labels["TAG"]
    assert member.name == "TAG" and member.choice is spec
    assert Labels(value) is member and member in Labels
    if sys.version_info >= (3, 12):
        assert value in Labels and spec not in Labels
