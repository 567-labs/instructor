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


def _safety(settings: Any, structured: bool) -> Any:
    if isinstance(settings, tuple):
        settings = list(settings) or {}
    if not isinstance(settings, dict):
        return settings
    thresholds = settings
    if structured:
        from google.genai.types import HarmBlockThreshold, HarmCategory

        thresholds = {
            c: thresholds.get(c, HarmBlockThreshold.OFF)
            for c in HarmCategory
            if c.name not in ("HARM_CATEGORY_UNSPECIFIED", "HARM_CATEGORY_JAILBREAK")
            and not c.name.startswith("HARM_CATEGORY_IMAGE_")
        }
    return [{"category": k, "threshold": v} for k, v in thresholds.items()]


def update_genai_kwargs(kwargs: _Payload, base_config: _Payload | None) -> _Payload:
    """Merge native options and generation aliases. None selects raw request defaults."""
    structured = base_config is not None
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
    if "safety_settings" in config or structured:
        default = [] if "safety_settings" in kwargs else {}
        config["safety_settings"] = _safety(config.get("safety_settings", default), structured)
    if kwargs.get("cached_content") is not None:
        config.setdefault("cached_content", kwargs["cached_content"])
    if config.get("cached_content") is not None:
        for field in ("system_instruction", "tools", "tool_config"):
            config.pop(field, None)
    return config
