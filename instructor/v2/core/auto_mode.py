"""Opt-in mode suggestions based on schema shape and declared provider support."""

from __future__ import annotations

from typing import Any

from instructor._types import TypeForm

from .provider_specs import PROVIDER_SPECS
from .providers import Mode, Provider
from .schema_analyzer import MAX_SIMPLE_SCORE, SchemaAnalysis, _analysis_for
from .schema_analyzer import analyze_schema as analyze_schema


def _preferences(analysis: SchemaAnalysis, strict: bool) -> tuple[Mode, ...]:
    match analysis.recommended_mode:
        case "MD_JSON":
            return Mode.MD_JSON, Mode.JSON, Mode.JSON_SCHEMA, Mode.TOOLS
        case "JSON_SCHEMA" if strict:
            return Mode.JSON_SCHEMA, Mode.TOOLS, Mode.MD_JSON, Mode.JSON
        case "JSON_SCHEMA" if analysis.complexity_score > MAX_SIMPLE_SCORE:
            return Mode.MD_JSON, Mode.JSON_SCHEMA, Mode.TOOLS, Mode.JSON
        case None if not strict:
            return Mode.TOOLS, Mode.MD_JSON, Mode.JSON_SCHEMA, Mode.JSON
    return Mode.TOOLS, Mode.JSON_SCHEMA, Mode.MD_JSON, Mode.JSON


def select_mode(
    response_model: TypeForm[Any],
    provider: Provider,
    *,
    prefer_strict: bool = True,
    analysis: SchemaAnalysis | None = None,
) -> Mode:
    """Suggest a declared mode for a model without changing client defaults.

    The ordering is a heuristic. A specific model or deployment may support
    fewer modes than its provider. For providers without declared modes,
    choose a mode supported by the deployment or use its client default.
    """
    spec = PROVIDER_SPECS.get(provider)
    if spec is None or not spec.supported_modes:
        raise ValueError(f"No structured-output modes are declared for {provider.value}")

    modes = spec.supported_modes
    if len(modes) == 1:
        return modes[0]
    shape = _analysis_for(response_model) if analysis is None else analysis
    return next((mode for mode in _preferences(shape, prefer_strict) if mode in modes), modes[0])
