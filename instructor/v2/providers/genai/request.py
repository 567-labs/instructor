"""Translate chat options while preserving native Google configuration."""

from __future__ import annotations

from pydantic.alias_generators import to_snake

from instructor._types import Payload

# Process native keys last so an explicit value wins over an alias.
_LEGACY_OPTIONS = {"max_tokens": "max_output_tokens", "n": "candidate_count", "stop": "stop_sequences"}
_NATIVE = (*_LEGACY_OPTIONS.values(), "temperature", "top_p", "top_k", "seed", "presence_penalty", "frequency_penalty")
OPENAI_TO_GEMINI_MAP = _LEGACY_OPTIONS | {name: name for name in _NATIVE}


def apply_openai_generation_config(
    generation_config: Payload, base_config: Payload, aliases: dict[str, str] = OPENAI_TO_GEMINI_MAP
) -> Payload:
    """Move OpenAI-style generation options into GenAI config keys."""
    for source, target in aliases.items():
        if (value := generation_config.pop(source, None)) is None:
            continue
        base_config[target] = [value] if target == "stop_sequences" and isinstance(value, str) else value
    return base_config


def _native_config(kwargs: Payload, base: Payload | None) -> Payload:
    config = kwargs.get("config") or {}
    fields = config if isinstance(config, dict) else vars(config)
    native = {k if k.islower() else to_snake(k): v for k, v in fields.items() if v is not None}
    overrides = {k: kwargs[k] for k in ("thinking_config", "safety_settings") if kwargs.get(k) is not None}
    if base is None:
        return overrides | native
    native.update(base)
    if "response_schema" in base:
        native.pop("response_json_schema", None)
    return native | overrides


def update_genai_kwargs(kwargs: Payload, base_config: Payload | None) -> Payload:
    """Merge native options and generation aliases. None selects raw request defaults."""
    config = apply_openai_generation_config(dict(kwargs.get("generation_config") or {}), {})
    apply_openai_generation_config(kwargs.copy(), config)
    config.update(_native_config(kwargs, base_config))
    # Omitted categories keep the backend's defaults. Never invent explicit thresholds.
    if isinstance(settings := config.get("safety_settings"), dict):
        config["safety_settings"] = [{"category": key, "threshold": value} for key, value in settings.items()]
    cached = config.get("cached_content", kwargs.get("cached_content"))
    if cached is not None:
        config["cached_content"] = cached
        for field in ("system_instruction", "tools", "tool_config"):
            config.pop(field, None)
    return config
