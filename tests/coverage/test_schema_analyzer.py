from __future__ import annotations

import warnings
from dataclasses import replace
from enum import Enum
from typing import Any

import pytest
from hypothesis import example, given, strategies as st
from pydantic import BaseModel, create_model

from instructor.v2.core import auto_mode
from instructor.v2.core.auto_mode import select_mode
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.core.schema_analyzer import SchemaAnalysis, SchemaFinding, Severity, _schema_depth, analyze_schema


class SimpleModel(BaseModel):
    name: str
    age: int


class ModelWithList(BaseModel):
    items: list[SimpleModel]


class RecursiveModel(BaseModel):
    value: str
    children: list[RecursiveModel] = []


class OptionalRecursiveModel(BaseModel):
    name: str
    parent: OptionalRecursiveModel | None = None


def fields(count: int) -> type[BaseModel]:
    names: dict[str, Any] = {f"field_{index}": (int, ...) for index in range(count)}
    return create_model(f"Fields{count}", **names)


def nested(depth: int) -> type[BaseModel]:
    child = fields(1)
    for i in range(1, depth):
        child = create_model(f"Level{i}", child=(child, ...))
    return child


def choices(count: int) -> type[BaseModel]:
    Options = Enum("Options", {f"A{i}": i for i in range(count)})
    return create_model(f"Choice{count}", item=(Options, ...))


class DataA(SimpleModel):
    name: str = "a"


class DataB(SimpleModel):
    name: str = "b"


class ModelWithOptionals(BaseModel):
    required_field: str
    optional_1: str | None = None
    optional_2: int | None = None
    optional_3: float | None = None


NestedModel = create_model("NestedModel", address=(fields(3), ...), name=(str, ...))
ModelWithUnion = create_model("ModelWithUnion", data=(DataA | DataB, ...))


@pytest.mark.parametrize(
    "model,total,depth,required,score,mode,codes",
    [
        (SimpleModel, 2, 1, 2, 12, None, ()),
        (fields(0), 0, 0, 0, 0, None, ()),
        (NestedModel, 5, 2, 5, 26, None, ()),
        (ModelWithUnion, 5, 2, 3, 26, None, ()),
        (ModelWithOptionals, 4, 1, 1, 16, None, ()),
        (ModelWithList, 3, 3, 3, 30, None, ()),
        (RecursiveModel, 2, 2, 1, 40, "MD_JSON", ("RECURSIVE_REF",)),
        (OptionalRecursiveModel, 2, 1, 1, 32, "MD_JSON", ("RECURSIVE_REF",)),
        (nested(6), 6, 6, 6, 44, "JSON_SCHEMA", ("DEPTH_HIGH",)),
        (nested(8), 8, 8, 8, 49, "JSON_SCHEMA", ("DEPTH_EXCESSIVE",)),
        (fields(12), 12, 1, 12, 33, None, ("WIDE_OBJECT",)),
        (fields(13), 13, 1, 13, 35, None, ("WIDE_OBJECT", "MANY_REQUIRED")),
        (choices(15), 1, 1, 1, 10, None, ()),
        (choices(16), 1, 1, 1, 10, None, ("ENUM_LARGE",)),
        (choices(50), 1, 1, 1, 10, None, ("ENUM_LARGE",)),
        (choices(51), 1, 1, 1, 10, None, ("ENUM_TOO_LARGE",)),
    ],
)
def test_analyzer(model, total, depth, required, score, mode, codes):
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        result = analyze_schema(model, warn=True)
    assert result.total_fields == total and result.max_depth == depth
    assert (result.num_required, result.num_optional) == (required, total - required)
    assert result.has_recursion == ("RECURSIVE_REF" in codes)
    assert result.estimated_token_overhead == total * 15
    assert (result.complexity_score, result.recommended_mode) == (score, mode)
    assert tuple(f.code for f in result.findings) == codes
    errors = {"ENUM_TOO_LARGE", "DEPTH_EXCESSIVE"}
    assert result.has_errors == bool(errors.intersection(codes))
    assert result.has_warnings == bool(set(codes) - errors)
    for finding, warning in zip(result.findings, emitted, strict=True):
        assert (
            str(warning.message) == f"[instructor] {finding.code}: {finding.message} Suggestion: {finding.suggestion}"
        )


@given(st.integers(), st.integers(), st.integers(), st.booleans())
def test_complexity_is_bounded_and_monotonic(count, depth, tokens, recursive):
    analysis = SchemaAnalysis(
        total_fields=count, max_depth=depth, estimated_token_overhead=tokens, has_recursion=recursive
    )
    score = analysis.complexity_score
    analysis.total_fields += 1
    analysis.max_depth += 1
    analysis.estimated_token_overhead += 1
    assert 0 <= score <= analysis.complexity_score <= 100


def test_cached_reports_are_private_including_mutable_findings():
    assert [s.value for s in Severity] == ["info", "warning", "error"]
    original = analyze_schema(RecursiveModel)
    report = analyze_schema(RecursiveModel)
    finding = report.findings[0]
    assert isinstance(finding, SchemaFinding) and finding.severity is Severity.WARNING and finding.path.startswith("$")
    finding.code = "edit"
    report.findings.clear()
    report.has_recursion = False
    assert analyze_schema(RecursiveModel) == original
    assert select_mode(RecursiveModel, Provider.OPENAI) is Mode.MD_JSON


def test_shared_definitions_count_once_and_preserve_depth():
    leaf = create_model("Leaf", value=(str, ...))
    branch = leaf
    for index in range(12):
        branch = create_model(f"Branch{index}", left=(branch, ...), right=(branch, ...))
    root = create_model("Root", short=(leaf, ...), deep=(branch, ...))
    report = analyze_schema(root)
    assert report.total_fields == 27
    assert report.max_depth == 14
    assert not report.has_recursion


def test_tuple_and_dictionary_values_are_analyzed():
    class Item(BaseModel):
        label: str

    class Container(BaseModel):
        by_id: dict[str, Item]
        pair: tuple[Item, Item]

    report = analyze_schema(Container)
    assert report.total_fields == 3
    assert report.max_depth == 3


@pytest.mark.parametrize("live", [True, False])
def test_rebuilds_and_dynamic_hooks_update_schema_recommendations(live):
    schema = {"properties": {"value": {}}}
    extra = (lambda data: data.update(schema)) if live else schema
    model = create_model("Changing", __config__={"json_schema_extra": extra})
    assert select_mode(model, Provider.OPENAI) is Mode.TOOLS
    for _ in range(4):
        schema["properties"] = {"inner": {"properties": schema["properties"]}}
    if not live:
        model.model_rebuild(force=True)
    assert analyze_schema(model).recommended_mode == "JSON_SCHEMA"
    assert select_mode(model, Provider.OPENAI) is Mode.JSON_SCHEMA


def test_boolean_items_and_missing_local_references(monkeypatch):
    class Container(BaseModel):
        pass

    monkeypatch.setattr(
        Container, "model_json_schema", lambda: {"type": "array", "prefixItems": [True, {"$ref": "#/$defs/Absent"}]}
    )
    report = analyze_schema(Container)
    assert report.max_depth == 1
    assert report.total_fields == 0


@pytest.mark.parametrize("count", [20, 21, 50, 51])
def test_field_thresholds(count: int) -> None:
    report = analyze_schema(fields(count))
    assert report.total_fields == report.num_required == count
    codes = {f.code for f in report.findings}
    assert ("MANY_FIELDS" in codes) == (20 < count <= 50)
    assert ("TOO_MANY_FIELDS" in codes) == (count > 50)
    assert report.has_errors == (count > 50)


@given(st.integers(0, 16), st.integers(0, 16))
def test_siblings_of_shared_references_count_once_per_use(left, right):
    def branch(n):
        return {"$ref": "#/$defs/Shared~1~0", "properties": {f"v{i}": {} for i in range(n)}}

    schema = {
        "$defs": {"Shared/~": {"properties": {"name": {}}, "required": ["name"]}},
        "properties": {"left": branch(left), "right": branch(right)},
    }
    result = SchemaAnalysis()
    assert _schema_depth(schema, result) == 2
    assert result.num_required == 1
    assert result.total_fields == result.num_optional + 1 == 3 + left + right


@pytest.mark.parametrize(
    "provider", [Provider.OPENAI, Provider.ANTHROPIC, Provider.GENAI, Provider.COHERE, Provider.MISTRAL]
)
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("model", [SimpleModel, ModelWithList])
def test_ordinary_models_prefer_tools(provider, model, strict):
    assert select_mode(model, provider, prefer_strict=strict) is Mode.TOOLS


def test_perplexity_only_suggests_its_declared_mode():
    assert select_mode(SimpleModel, Provider.PERPLEXITY) is Mode.MD_JSON


@pytest.mark.parametrize("model", [RecursiveModel, OptionalRecursiveModel])
def test_recursive_models_and_precomputed_recursion_prefer_json(model):
    for provider, mode in (
        (Provider.OPENAI, Mode.MD_JSON),
        (Provider.ANTHROPIC, Mode.JSON),
        (Provider.GENAI, Mode.JSON),
    ):
        assert select_mode(model, provider) is mode
        assert select_mode(SimpleModel, provider, analysis=analyze_schema(model)) is mode


@pytest.mark.parametrize("provider", [Provider.OPENAI, Provider.BEDROCK])
def test_deep_models_prefer_strict_schemas(provider):
    model = nested(6)
    assert select_mode(model, provider) is Mode.JSON_SCHEMA
    assert select_mode(model, provider, prefer_strict=False) is Mode.TOOLS


@pytest.mark.parametrize("provider", [Provider.OPENAI, Provider.MISTRAL, Provider.BEDROCK])
@given(tokens=st.integers(0, 2400), strict=st.booleans())
@example(tokens=1600, strict=True)
@example(tokens=1700, strict=True)
@example(tokens=1700, strict=False)
def test_shallow_precomputed_score_controls_mode(provider, tokens, strict):
    analysis = SchemaAnalysis(total_fields=15, max_depth=3, estimated_token_overhead=tokens)
    assert analysis.complexity_score == 54 + min(tokens // 100, 18)
    high = Mode.JSON_SCHEMA if strict else Mode.MD_JSON
    assert select_mode(SimpleModel, provider, analysis=analysis, prefer_strict=strict) is (
        high if tokens >= 1700 else Mode.TOOLS
    )


@given(st.lists(st.sampled_from(list(Mode)), unique=True), st.booleans(), st.booleans(), st.integers(0, 20))
def test_every_suggestion_is_supported_even_by_a_custom_provider(modes, strict, recursive, depth):
    spec = replace(auto_mode.PROVIDER_SPECS[Provider.OPENAI], supported_modes=tuple(modes))
    analysis = SchemaAnalysis(has_recursion=recursive, max_depth=depth, total_fields=42, estimated_token_overhead=1800)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(auto_mode, "PROVIDER_SPECS", {Provider.OPENAI: spec})
        if not modes:
            with pytest.raises(ValueError, match="No structured-output modes"):
                select_mode(SimpleModel, Provider.OPENAI)
            return
        mode = select_mode(SimpleModel, Provider.OPENAI, analysis=analysis, prefer_strict=strict)
        assert mode in modes
        if set(modes).isdisjoint([Mode.JSON, Mode.MD_JSON, Mode.JSON_SCHEMA, Mode.TOOLS]):
            assert mode == modes[0]


@pytest.mark.parametrize("provider", [Provider.UNKNOWN, Provider.OLLAMA])
def test_no_declared_modes_requires_deployment_choice(provider):
    with pytest.raises(ValueError, match="No structured-output modes"):
        select_mode(SimpleModel, provider)


@given(st.text(alphabet="abc/ ~é%", min_size=1, max_size=16), st.booleans())
def test_equivalent_pointers_count_a_definition_once_and_detect_back_edges(name, recursive):
    from urllib.parse import quote

    key = quote(name.replace("~", "~0").replace("/", "~1"))
    child = {"properties": {"back": {"$ref": "#"} if recursive else {}}}
    schema = {"properties": {name: child, "link": {"$ref": "#/properties/" + key}}}
    report = SchemaAnalysis()
    assert _schema_depth(schema, report) == 2
    assert report.has_recursion is recursive
    assert report.num_optional == report.total_fields == 3


@given(st.one_of(st.text(), st.integers(), st.none(), st.lists(st.integers())))
def test_reference_to_data_cannot_replace_a_schema(value):
    from instructor.v2.providers.openai.schema import make_strict_schema

    with pytest.raises(ValueError, match="must target a schema"):
        make_strict_schema({"$ref": "#/const", "const": value})


def test_back_edge_from_reference_target_through_a_property():
    a = {"properties": {"b": {"$ref": "#/properties/a"}}}
    schema = {"$ref": "#/properties/a/properties/b", "properties": {"a": a}}
    report = SchemaAnalysis()
    assert _schema_depth(schema, report) == 2
    assert report.has_recursion and report.total_fields == 2


def test_analysis_uses_the_same_annotation_as_the_request():
    from dataclasses import dataclass

    from typing_extensions import TypeAliasType

    @dataclass(frozen=True, slots=True)
    class Year:
        value: int

    Period = TypeAliasType("Period", Year | None)
    assert analyze_schema(Period) == analyze_schema(Year | None)
    assert analyze_schema(Period).total_fields == 2  # Envelope and value.
    assert select_mode(RecursiveModel | None, Provider.OPENAI) is Mode.MD_JSON
    with pytest.raises(TypeError, match="no schema"):
        analyze_schema(None)
