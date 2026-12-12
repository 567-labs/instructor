"""Single source of truth for v2 provider capabilities and public bindings."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from instructor.models import _EXAMPLES
from instructor.v2.core.mode import DEPRECATED_TO_CORE, Mode
from instructor.v2.core.openai_endpoints import CHAT, OPENAI_ENDPOINTS, PARALLEL_CHAT, STRUCTURED_CHAT
from instructor.v2.core.providers import Provider, provider_from_mode


@dataclass(frozen=True)
class ProviderSpec:
    provider: Provider
    canonical_provider: Provider
    aliases: tuple[str, ...]
    handler_module: str | None
    supported_modes: tuple[Mode, ...]
    unsupported_modes: tuple[Mode, ...]
    legacy_modes: Mapping[Mode, Mode]
    from_function: str | None
    client_module: str | None
    sdk_module: str | None
    provider_string: str | None = None
    basic_modes: tuple[Mode, ...] = ()
    async_modes: tuple[Mode, ...] = ()
    missing_sdk_message: str | None = None

    @property
    def client_provider(self) -> Provider:
        """Registry key of the bound client. A shared SDK need not imply a shared key."""
        if self.provider is Provider.LITELLM:
            return Provider.OPENAI
        return self.provider if self.from_function else self.canonical_provider

    @property
    def extra(self) -> str:
        if self.sdk_module in ("openai", "google.genai", "cerebras.cloud.sdk"):
            return self.sdk_module.replace(".", "-")
        return "fireworks-ai" if self.provider is Provider.FIREWORKS else self.provider.value

    def sdk_hint(self, module: str | None = None) -> str:
        sdk = (module or self.sdk_module or self.provider.value).replace(".", "-").replace("_", "-")
        reason = self.missing_sdk_message or (f"The {sdk} package is required" if module else f"{sdk} is not installed")
        return f'{reason}. Install it with `uv pip install "instructor[{self.extra}]"`.'

    def default_mode(self, model: str | None = None) -> Mode:
        """Choose the initial mode locally. No credentials or capability probes are needed."""
        if self.provider is Provider.OLLAMA:
            return Mode.TOOLS if model and _OLLAMA_TOOLS.search(model) else Mode.JSON
        if self.provider is Provider.BEDROCK and model:
            return Mode.TOOLS if re.search("anthropic|claude", model, re.I) else Mode.MD_JSON
        if endpoint := OPENAI_ENDPOINTS.get(self.provider):
            return endpoint.default_mode
        return {Provider.GEMINI: Mode.JSON, Provider.PERPLEXITY: Mode.MD_JSON}.get(self.provider, Mode.TOOLS)


_OLLAMA_TOOLS = re.compile(
    r"llama(?:3\.[12]|4)|mistral-nemo|firefunction-v2|command-[ar]|qwen(?:2\.5|3)|devstral", re.I
)
_BASIC = STRUCTURED_CHAT[:-1]
_OPENAI = (*PARALLEL_CHAT, Mode.RESPONSES_TOOLS)
_BEDROCK = (Mode.TOOLS, Mode.TOOLS_STRICT, Mode.JSON_SCHEMA, Mode.MD_JSON)
_GENAI = (Mode.TOOLS, Mode.JSON, Mode.PARALLEL_TOOLS)


_LEGACY: dict[Provider, dict[Mode, Mode]] = {}
# Historical provider tables list tool aliases before JSON aliases.
for _old, _new in sorted(DEPRECATED_TO_CORE.items(), key=lambda pair: pair[1] is not Mode.TOOLS):
    _owner = provider_from_mode(_old, Provider.UNKNOWN)
    _LEGACY.setdefault(_owner, {})[_old] = _new


def _spec(
    provider: Provider,
    sdk: str | None,
    supported: tuple[Mode, ...] = _BASIC,
    *,
    checked: tuple[Mode, ...] = (Mode.PARALLEL_TOOLS, Mode.RESPONSES_TOOLS),
    canonical: Provider | None = None,
    client: str | None = None,
    handler: str | None = None,
    basic: tuple[Mode, ...] = (),
    missing: str | None = None,
) -> ProviderSpec:
    name = "azure" if provider is Provider.AZURE_OPENAI else provider.value
    factory = client or (name if supported and canonical is not Provider.GENAI else None)
    # OpenAI gateways accept generic legacy modes only for supported targets.
    legacy = {}
    if sdk == "openai":
        legacy = {old: new for old, new in _LEGACY[Provider.UNKNOWN].items() if new in supported}
    if sdk == "google.genai":
        legacy[Mode.MD_JSON] = Mode.JSON
        for spelling in (Provider.GEMINI, Provider.VERTEXAI, Provider.GENAI):
            legacy.update(_LEGACY[spelling])
    else:
        legacy.update(_LEGACY.get(provider, {}))
    prefix = "google" if provider is Provider.GENAI else provider.value
    return ProviderSpec(
        provider=provider,
        canonical_provider=canonical or provider,
        aliases=(name, prefix) if provider is Provider.AZURE_OPENAI else (prefix,),
        handler_module=f"instructor.v2.providers.{handler or name}.handlers" if supported else None,
        supported_modes=supported,
        unsupported_modes=tuple(m for m in checked if supported and m not in supported),
        legacy_modes=MappingProxyType(legacy),
        from_function=f"from_{name}" if factory else None,
        client_module=f"instructor.v2.providers.{factory}.client" if factory else None,
        sdk_module=sdk,
        provider_string=_EXAMPLES[prefix] if basic else None,
        basic_modes=basic,
        async_modes=basic,
        missing_sdk_message=missing,
    )


def _gateway(provider: Provider, modes: tuple[Mode, ...] = PARALLEL_CHAT) -> ProviderSpec:
    return _spec(provider, "openai", modes, client="openai", handler="openai", checked=_OPENAI)


_BUILTINS = (
    *(_gateway(p, endpoint.modes) for p, endpoint in OPENAI_ENDPOINTS.items()),
    _spec(Provider.OPENAI, "openai", _OPENAI, basic=_BASIC),
    *map(_gateway, (Provider.ANYSCALE, Provider.TOGETHER, Provider.DATABRICKS)),
    _spec(Provider.DEEPSEEK, "openai", PARALLEL_CHAT, client="openai", checked=_OPENAI),
    _spec(Provider.OPENROUTER, "openai", PARALLEL_CHAT, handler="openai"),
    _spec(
        Provider.ANTHROPIC,
        "anthropic",
        (Mode.TOOLS, Mode.JSON, Mode.JSON_SCHEMA, Mode.PARALLEL_TOOLS),
        checked=PARALLEL_CHAT,
        basic=(Mode.TOOLS, Mode.JSON_SCHEMA),
    ),
    _spec(Provider.GENAI, "google.genai", _GENAI, checked=(Mode.JSON_SCHEMA, Mode.RESPONSES_TOOLS), basic=_GENAI[:2]),
    _spec(Provider.GENERATIVE_AI, "google.genai", (), canonical=Provider.GENAI),
    _spec(Provider.GEMINI, "google.genai", _GENAI, handler="genai", canonical=Provider.GENAI),
    _spec(Provider.COHERE, "cohere", basic=_BASIC),
    _spec(Provider.PERPLEXITY, "openai", (Mode.MD_JSON,), checked=(Mode.JSON, *STRUCTURED_CHAT, Mode.RESPONSES_TOOLS)),
    _spec(Provider.XAI, "xai_sdk", STRUCTURED_CHAT, basic=_BASIC, missing="Missing optional dependency `xai-sdk`"),
    _spec(Provider.GROQ, "groq", CHAT, basic=_BASIC, handler="openai"),
    _spec(Provider.MISTRAL, "mistralai", basic=_BASIC),
    _spec(Provider.FIREWORKS, "fireworks", CHAT, basic=_BASIC, handler="openai"),
    _spec(
        Provider.CEREBRAS,
        "cerebras.cloud.sdk",
        PARALLEL_CHAT,
        basic=_BASIC,
        handler="openai",
        missing="cerebras is not installed",
    ),
    _spec(Provider.WRITER, "writerai", basic=_BASIC, missing="writer-sdk is not installed"),
    _spec(Provider.BEDROCK, "botocore", _BEDROCK, basic=_BEDROCK),
    _spec(Provider.VERTEXAI, "google.genai", _GENAI, handler="genai", canonical=Provider.GENAI),
    _spec(Provider.AZURE_OPENAI, "openai", _OPENAI, basic=_BASIC, canonical=Provider.OPENAI, handler="openai"),
    _spec(Provider.OLLAMA, "openai", (), canonical=Provider.OPENAI),
    _spec(Provider.LITELLM, None, (), client="litellm"),
)

PROVIDER_SPECS = MappingProxyType({s.provider: s for s in _BUILTINS})
ALIAS_TO_PROVIDER = MappingProxyType({alias: s.provider for s in _BUILTINS for alias in s.aliases})
FACTORIES = MappingProxyType({s.from_function: s for s in _BUILTINS if s.from_function})
PUBLIC_FACTORY_ATTRS = MappingProxyType(
    {name: (s.client_module, name) for name, s in FACTORIES.items() if s.client_module}
)
HANDLER_SPECS = MappingProxyType(
    {s.provider: (s.handler_module, s.supported_modes) for s in _BUILTINS if s.handler_module}
)
