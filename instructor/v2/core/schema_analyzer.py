"""Inspect schema shape and report potential extraction problems."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

from pydantic import BaseModel

from instructor._types import TypeForm

from .utils import is_model
from .wire_schema import Schema, _derived_schema, _local_ref


class Severity(Enum):
    """Severity level for schema analysis findings."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass
class SchemaFinding:
    """A single finding from schema analysis."""

    severity: Severity
    code: str
    message: str
    path: str = ""
    suggestion: str = ""


@dataclass
class SchemaAnalysis:
    """Complete analysis result for a schema."""

    findings: list[SchemaFinding] = field(default_factory=list)
    total_fields: int = 0
    max_depth: int = 0
    has_recursion: bool = False
    num_required: int = 0
    num_optional: int = 0
    estimated_token_overhead: int = 0

    def _report(self, code: str, message: str, path: str = "", *, error: bool = False) -> None:
        suggestion, severe = _FINDINGS[code]
        level, code = (Severity.ERROR, severe) if error else (Severity.WARNING, code)
        self.findings.append(SchemaFinding(level, code, message, path, suggestion))

    @property
    def has_errors(self) -> bool:
        return any(f.severity == Severity.ERROR for f in self.findings)

    @property
    def has_warnings(self) -> bool:
        return any(f.severity == Severity.WARNING for f in self.findings)

    @property
    def complexity_score(self) -> int:
        """Score from 0-100 representing schema complexity."""
        score = min(self.total_fields * 2, 30)
        score += min(self.max_depth * 8, 32)
        score += 20 if self.has_recursion else 0
        score += min(self.estimated_token_overhead // 100, 18)
        return max(0, score)

    @property
    def recommended_mode(self) -> str | None:
        """Suggest a provider-independent starting point based on schema shape."""
        if self.has_recursion:
            return "MD_JSON"
        if self.max_depth > MAX_DEPTH_WARNING or self.complexity_score > MAX_SIMPLE_SCORE:
            return "JSON_SCHEMA"
        return None


# Thresholds for warnings and errors
MAX_SIMPLE_SCORE = 70
MAX_DEPTH_WARNING = 4
MAX_DEPTH_ERROR = 7
MAX_FIELDS_WARNING = 20
MAX_FIELDS_ERROR = 50
MAX_ENUM_VALUES_WARNING = 15
MAX_ENUM_VALUES_ERROR = 50
MAX_REQUIRED_FIELDS_WARNING = 12
MAX_PROPERTIES_PER_OBJECT_WARNING = 10
ESTIMATED_TOKENS_PER_FIELD = 15

_FINDINGS = {
    "DEPTH_HIGH": ("Flatten nested objects or extract sub-models separately.", "DEPTH_EXCESSIVE"),
    "MANY_FIELDS": ("Split the extraction into smaller calls.", "TOO_MANY_FIELDS"),
    "MANY_REQUIRED": ("Supply defaults when possible.", ""),
    "ENUM_LARGE": ("Review the size of the enumerated choice set.", "ENUM_TOO_LARGE"),
    "WIDE_OBJECT": ("Consider grouping related properties.", ""),
    "RECURSIVE_REF": ("Check support for recursion.", ""),
}


def _analysis_for(model: TypeForm[Any]) -> SchemaAnalysis:
    if model is None:
        raise TypeError("Raw responses have no schema. Pass a response type to analyze.")
    if not is_model(model):
        from .response_model import prepare_response_model

        model = prepare_response_model(model)
    return _derived_schema(model, _analyze)


def analyze_schema(response_model: TypeForm[Any], *, warn: bool = False) -> SchemaAnalysis:
    """Analyze the schema sent for a response annotation. The findings belong to the caller."""
    analysis = _analysis_for(response_model)
    if warn:
        for finding in analysis.findings:
            warnings.warn(
                f"[instructor] {finding.code}: {finding.message} Suggestion: {finding.suggestion}", stacklevel=2
            )
    return replace(analysis, findings=[replace(f) for f in analysis.findings])


def _analyze(response_model: type[BaseModel]) -> SchemaAnalysis:
    analysis = SchemaAnalysis()
    analysis.max_depth = _schema_depth(response_model.model_json_schema(), analysis)
    analysis.estimated_token_overhead = analysis.total_fields * ESTIMATED_TOKENS_PER_FIELD
    depth, count, required = analysis.max_depth, analysis.total_fields, analysis.num_required
    if depth > MAX_DEPTH_WARNING:
        analysis._report("DEPTH_HIGH", f"Schema depth is {depth}.", error=depth > MAX_DEPTH_ERROR)
    if count > MAX_FIELDS_WARNING:
        analysis._report("MANY_FIELDS", f"Schema has {count} fields.", error=count > MAX_FIELDS_ERROR)
    if required > MAX_REQUIRED_FIELDS_WARNING:
        analysis._report("MANY_REQUIRED", f"Schema requires {required} fields.")
    return analysis


def _children(
    schema: Schema, analysis: SchemaAnalysis, node: Any, path: str, via: str
) -> Iterator[tuple[int, Any, str, str]]:
    """Only fields and collection elements increase depth. Constraints apply at the same level."""
    if not isinstance(node, dict):
        return
    path = f"{path}.${via}" if via else path
    if isinstance(ref := node.get("$ref"), str):
        name = ref.removeprefix("#/$defs/").replace("~1", "/").replace("~0", "~")
        with suppress(LookupError, TypeError, ValueError):  # Analysis is advisory.
            yield 0, _local_ref(schema, ref), path, name
    for key in ("anyOf", "oneOf", "allOf"):
        for index, child in enumerate(node.get(key, ())):
            yield 0, child, f"{path}.{key}[{index}]", ""
    yield from ((1, child, path + suffix, "") for suffix, child in _members(node, analysis, path))


def _schema_depth(schema: Schema, analysis: SchemaAnalysis) -> int:
    """Count declared fields once per definition and measure the deepest use."""
    heights: dict[int, int | None] = {}  # None marks an active schema, regardless of the pointer spelling.

    def walk(node: Any, path: str, via: str = "") -> int:
        key = id(node)
        if (height := heights.get(key)) is not None:
            return height
        if key in heights:
            analysis.has_recursion = True
            analysis._report("RECURSIVE_REF", f"Recursive reference to {via or path}.", path)
            return 0
        heights[key] = None
        children = _children(schema, analysis, node, path, via)
        depth = heights[key] = max((step + walk(child, loc, ref) for step, child, loc, ref in children), default=0)
        return depth

    return walk(schema, "$")


def _members(node: Schema, analysis: SchemaAnalysis, path: str) -> Iterator[tuple[str, Any]]:
    """Report the current shape and visit children that add a level of nesting."""
    choices = len(node.get("enum", ()))
    if choices > MAX_ENUM_VALUES_WARNING:
        analysis._report(
            "ENUM_LARGE", f"Enum at {path} has {choices} values.", path, error=choices > MAX_ENUM_VALUES_ERROR
        )
    if properties := node.get("properties"):
        count = len(properties)
        required = len(properties.keys() & set(node.get("required", ())))
        analysis.total_fields += count
        analysis.num_required += required
        analysis.num_optional += count - required
        if count > MAX_PROPERTIES_PER_OBJECT_WARNING:
            analysis._report("WIDE_OBJECT", f"Object at {path} has {count} properties.", path)
        yield from ((f".{key}", value) for key, value in properties.items())
    if isinstance(node.get("additionalProperties"), dict):
        yield ".*", node["additionalProperties"]
    if "items" in node:
        yield "[]", node["items"]
    yield from ((f"[{i}]", child) for i, child in enumerate(node.get("prefixItems", ())))
