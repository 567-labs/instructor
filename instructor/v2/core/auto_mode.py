"""Opt-in mode suggestions based on schema shape and declared provider support."""

from __future__ import annotations

from typing import Any

from instructor._types import TypeForm

from .provider_specs import PROVIDER_SPECS
from .providers import Mode, Provider
from .schema_analyzer import MAX_DEPTH_WARNING, MAX_SIMPLE_SCORE, SchemaAnalysis, _analysis_for
from .schema_analyzer import analyze_schema as analyze_schema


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
    if analysis is None:
        analysis = _analysis_for(response_model)
    if analysis.has_recursion:
        preference = (Mode.MD_JSON, Mode.JSON, Mode.JSON_SCHEMA, Mode.TOOLS)
    elif prefer_strict and analysis.recommended_mode == "JSON_SCHEMA":
        preference = (Mode.JSON_SCHEMA, Mode.TOOLS, Mode.MD_JSON, Mode.JSON)
    elif not prefer_strict and analysis.complexity_score > MAX_SIMPLE_SCORE:
        preference = (Mode.MD_JSON, Mode.JSON_SCHEMA, Mode.TOOLS, Mode.JSON)
    elif prefer_strict or analysis.max_depth > MAX_DEPTH_WARNING:
        preference = (Mode.TOOLS, Mode.JSON_SCHEMA, Mode.MD_JSON, Mode.JSON)
    else:
        preference = (Mode.TOOLS, Mode.MD_JSON, Mode.JSON_SCHEMA, Mode.JSON)
    for mode in preference:
        if mode in modes:
            return mode
    return modes[0]
