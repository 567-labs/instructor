"""Live capabilities describe the model under test. SDK bindings come from Instructor."""

import os

from instructor import Mode
from instructor.models import _EXAMPLES, _OPENAI_MODEL
from instructor.v2.core.provider_specs import ALIAS_TO_PROVIDER, PROVIDER_SPECS

DOCUMENTED = {p: m for p, m in _EXAMPLES.items() if p not in {"azure_openai", "bedrock"}}
SMOKE_ONLY = ("deepseek", "groq", "together")
CORE = tuple(p for p in DOCUMENTED if p not in SMOKE_ONLY)
WRAPPED = (*CORE, "bedrock", "azure_openai")
FACTORY = (*WRAPPED, "vertexai")
TYPED = ("openai", "anthropic")
ENUM = (*TYPED, "writer")
RAW = (*TYPED, "google", "openrouter", "cohere", "xai")
VISION = TYPED
AUDIO = {"openai": {"model": "gpt-audio-1.5", "modalities": ["text"]}, "google": {}}
BLOCKS = ("anthropic",)
PATCHABLE = ("openai",)
COMPLETION_LIMIT = {"openai": "max_completion_tokens"}
SIGNED_CONTENT = ("google",)
NATIVE_PARTS = ("google", "vertexai")
SCHEMA_MODE = {"google": Mode.JSON}
ASYNC_FLAG = {"google": "use_async", "mistral": "use_async", "bedrock": "async_client"}
DECISIONS = {"typesafe": "jev-latest", "openrouter": "typesafe/jev-1.13", "openai": _OPENAI_MODEL}
ORDERED_ANSWERS = ("openai",)
METERED = ("openrouter",)
MODEL_ENV = dict(google="GOOGLE_GENAI_MODEL", openrouter="OPENROUTER_MODEL", azure_openai="AZURE_OPENAI_DEPLOYMENT")
CREDENTIALS = {
    "cohere": (("CO_API_KEY",), ("COHERE_API_KEY",)),
    "vertexai": (("GOOGLE_CLOUD_PROJECT", "GOOGLE_APPLICATION_CREDENTIALS"),),
    "bedrock": (("AWS_PROFILE",), ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")),
    "azure_openai": tuple(("AZURE_OPENAI_ENDPOINT", key) for key in ("AZURE_OPENAI_AD_TOKEN", "AZURE_OPENAI_API_KEY")),
}

SPECS = {p: PROVIDER_SPECS[ALIAS_TO_PROVIDER[p]] for p in (*FACTORY, *SMOKE_ONLY)}

RESPONSES = ("openai", Mode.RESPONSES_TOOLS)
STREAMS = [(p, SCHEMA_MODE.get(p)) for p in CORE] + [RESPONSES]
MODES = [(p, m) for p in WRAPPED for m in SPECS[p].basic_modes or (SPECS[p].default_mode(),)]
MODES += [RESPONSES, ("azure_openai", Mode.JSON)]


def model_for(prefix: str, *, decisions: bool = False) -> str:
    """Accept an optional outer prefix. Keep slashes and case in the model ID."""
    aliases = {"gemini": "google", "vertexai": "google", "azure": "azure_openai"}
    catalog = aliases.get(prefix, prefix)
    setting = f"{prefix.upper()}_DECISIONS_MODEL" if decisions else MODEL_ENV.get(catalog)
    model = (os.getenv(setting) if setting else None) or (DECISIONS if decisions else _EXAMPLES)[catalog]
    owner, sep, suffix = model.partition("/")
    outer = aliases.get(owner.lower(), owner.lower())
    return prefix + "/" + (suffix if sep and outer == catalog else model)
