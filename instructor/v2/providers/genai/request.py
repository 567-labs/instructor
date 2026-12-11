"""Translate chat options while preserving native Google configuration."""

from __future__ import annotations

from typing import Any

from pydantic.alias_generators import to_snake

_Payload = dict[str, Any]
_LEGACY_OPTIONS = {
    "max_tokens": "max_output_tokens",
    "temperature": "temperature",
    "n": "candidate_count",
    "top_p": "top_p",
    "stop": "stop_sequences",
}
_NATIVE = (*_LEGACY_OPTIONS.values(), "top_k", "seed", "presence_penalty", "frequency_penalty")
OPENAI_TO_GEMINI_MAP = _LEGACY_OPTIONS | {name: name for name in _NATIVE}


def apply_openai_generation_config(
    generation_config: _Payload, base_config: _Payload, aliases: dict[str, str] = OPENAI_TO_GEMINI_MAP
) -> _Payload:
    """Move OpenAI-style generation options into GenAI config keys."""
    for source, target in aliases.items():
        if (value := generation_config.pop(source, None)) is not None:
            base_config[target] = [value] if target == "stop_sequences" and isinstance(value, str) else value
    return base_config


def update_genai_kwargs(kwargs: _Payload, base_config: _Payload | None) -> _Payload:
    """Merge native options and generation aliases. None selects raw request defaults."""
    config = apply_openai_generation_config(dict(kwargs.get("generation_config") or {}), {})
    apply_openai_generation_config(kwargs.copy(), config)
    user = kwargs.get("config") or {}
    native = user if isinstance(user, dict) else vars(user)
    overrides = {k: kwargs[k] for k in ("thinking_config", "safety_settings") if kwargs.get(k) is not None}
    config.update(overrides)
    config.update((k if k.islower() else to_snake(k), v) for k, v in native.items() if v is not None)
    if base_config is not None:
        config.update(base_config)
        config.update(overrides)
        if "response_schema" in base_config:
            config.pop("response_json_schema", None)
    # Omitted categories keep the backend's defaults. Never invent explicit thresholds.
    if isinstance(settings := config.get("safety_settings"), dict):
        config["safety_settings"] = [{"category": key, "threshold": value} for key, value in settings.items()]
    if kwargs.get("cached_content") is not None:
        config.setdefault("cached_content", kwargs["cached_content"])
    if config.get("cached_content") is not None:
        for field in ("system_instruction", "tools", "tool_config"):
            config.pop(field, None)
    return config
