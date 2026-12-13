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

    def _report(self, code: str, message: str, suggestion: str, path: str = "") -> None:
        level = Severity.ERROR if code in {"DEPTH_EXCESSIVE", "TOO_MANY_FIELDS", "ENUM_TOO_LARGE"} else Severity.WARNING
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
    report = analysis._report
    if depth > MAX_DEPTH_WARNING:
        code = "DEPTH_EXCESSIVE" if depth > MAX_DEPTH_ERROR else "DEPTH_HIGH"
        report(code, f"Schema depth is {depth}.", "Flatten nested objects or extract sub-models separately.")
    if count > MAX_FIELDS_WARNING:
        code = "TOO_MANY_FIELDS" if count > MAX_FIELDS_ERROR else "MANY_FIELDS"
        report(code, f"Schema has {count} fields.", "Split the extraction into smaller calls.")
    if required > MAX_REQUIRED_FIELDS_WARNING:
        report("MANY_REQUIRED", f"Schema requires {required} fields.", "Supply defaults when possible.")
    return analysis


def _children(schema: Schema, analysis: SchemaAnalysis, node: Schema, path: str) -> Iterator[tuple[int, Any, str, str]]:
    """Only fields and collection elements increase depth. Constraints apply at the same level."""
    if isinstance(ref := node.get("$ref"), str):
        name = ref.removeprefix("#/$defs/").replace("~1", "/").replace("~0", "~")
        with suppress(LookupError, TypeError, ValueError):  # Analysis is advisory.
            yield 0, _local_ref(schema, ref), path, name
        if len(node) == 1:
            return
    for key in ("anyOf", "oneOf", "allOf"):
        for index, child in enumerate(node.get(key, ())):
            yield 0, child, f"{path}.{key}[{index}]", ""
    for suffix, child in _members(node, analysis, path):
        yield 1, child, path + suffix, ""


def _schema_depth(schema: Schema, analysis: SchemaAnalysis) -> int:
    """Count declared fields once per definition and measure the deepest use."""
    report = analysis._report
    heights: dict[int, int | None] = {}  # None marks an active schema, regardless of the pointer spelling.

    def walk(node: Any, path: str, via: str = "") -> int:
        if not isinstance(node, dict):
            return 0
        key = id(node)
        if key in heights:
            height = heights[key]
            if height is None:
                analysis.has_recursion = True
                report("RECURSIVE_REF", f"Recursive reference to {via or path}.", "Check support for recursion.", path)
            return height or 0
        heights[key] = None
        path = f"{path}.${via}" if via else path
        depth = 0
        for step, child, location, ref in _children(schema, analysis, node, path):
            depth = max(depth, step + walk(child, location, ref))
        heights[key] = depth
        return depth

    return walk(schema, "$")


def _members(node: Schema, analysis: SchemaAnalysis, path: str) -> Iterator[tuple[str, Any]]:
    """Report the current shape and visit children that add a level of nesting."""
    report = analysis._report
    choices = len(node.get("enum", ()))
    if choices > MAX_ENUM_VALUES_WARNING:
        code = "ENUM_TOO_LARGE" if choices > MAX_ENUM_VALUES_ERROR else "ENUM_LARGE"
        report(code, f"Enum at {path} has {choices} values.", "Review the size of the enumerated choice set.", path)
    if properties := node.get("properties"):
        count = len(properties)
        required = len(properties.keys() & set(node.get("required", ())))
        analysis.total_fields += count
        analysis.num_required += required
        analysis.num_optional += count - required
        if count > MAX_PROPERTIES_PER_OBJECT_WARNING:
            message = f"Object at {path} has {count} properties."
            report("WIDE_OBJECT", message, "Consider grouping related properties.", path)
        yield from ((f".{key}", value) for key, value in properties.items())
    if isinstance(node.get("additionalProperties"), dict):
        yield ".*", node["additionalProperties"]
    if "items" in node:
        yield "[]", node["items"]
    yield from ((f"[{i}]", child) for i, child in enumerate(node.get("prefixItems", ())))
