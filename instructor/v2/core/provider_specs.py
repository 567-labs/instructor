"""Single source of truth for v2 provider capabilities and public bindings."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import cache, partial
from types import MappingProxyType

from instructor import _export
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
        if model and self.provider in _TOOL_MODELS:
            tools, fallback = _TOOL_MODELS[self.provider]
            return Mode.TOOLS if tools.search(model) else fallback
        return _DEFAULTS.get(self.provider, Mode.TOOLS)


_OLLAMA_TOOLS = re.compile(
    r"llama(?:3\.[12]|4)|mistral-nemo|firefunction-v2|command-[ar]|qwen(?:2\.5|3)|devstral", re.I
)
_TOOL_MODELS = {
    Provider.OLLAMA: (_OLLAMA_TOOLS, Mode.JSON),
    Provider.BEDROCK: (re.compile("anthropic|claude", re.I), Mode.MD_JSON),
}
_ALIASES = {Provider.GENAI: ("google",), Provider.AZURE_OPENAI: ("azure", "azure_openai")}
_BASIC = STRUCTURED_CHAT[:-1]
_OPENAI = (*PARALLEL_CHAT, Mode.RESPONSES_TOOLS)
_BEDROCK = (Mode.TOOLS, Mode.TOOLS_STRICT, Mode.JSON_SCHEMA, Mode.MD_JSON)
_ANTHROPIC = (Mode.TOOLS, Mode.JSON, Mode.JSON_SCHEMA, Mode.PARALLEL_TOOLS)
_GENAI = (Mode.TOOLS, Mode.JSON, Mode.PARALLEL_TOOLS)
_DEFAULTS = {p: endpoint.default_mode for p, endpoint in OPENAI_ENDPOINTS.items()}
_DEFAULTS.update({Provider.GEMINI: Mode.JSON, Provider.OLLAMA: Mode.JSON, Provider.PERPLEXITY: Mode.MD_JSON})

_LEGACY: dict[Provider, dict[Mode, Mode]] = {}
# Historical provider tables list tool aliases before JSON aliases.
for _old, _new in sorted(DEPRECATED_TO_CORE.items(), key=lambda pair: pair[1] is not Mode.TOOLS):
    _owner = provider_from_mode(_old, Provider.UNKNOWN)
    _LEGACY.setdefault(_owner, {})[_old] = _new

_LEGACY[Provider.GENAI] = (
    {Mode.MD_JSON: Mode.JSON} | _LEGACY[Provider.GEMINI] | _LEGACY[Provider.VERTEXAI] | _LEGACY[Provider.GENAI]
)


def _legacy_modes(
    owner: Provider, provider: Provider, sdk: str | None, supported: tuple[Mode, ...]
) -> Mapping[Mode, Mode]:
    legacy = _LEGACY.get(owner, {}) | _LEGACY.get(provider, {})
    # OpenAI gateways accept generic legacy modes only for supported targets.
    if sdk == "openai":
        legacy = {old: new for old, new in _LEGACY[Provider.UNKNOWN].items() if new in supported} | legacy
    return MappingProxyType(legacy)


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
    aliases = _ALIASES.get(provider, (provider.value,))
    # Aliases reuse the canonical factory unless they declare their own client.
    owner, name = (provider, provider.value) if canonical is None else (canonical, client)
    factory, module = (f"from_{name}", f"instructor.v2.providers.{client or name}.client") if name else (None, None)
    return ProviderSpec(
        provider=provider,
        canonical_provider=owner,
        aliases=aliases,
        handler_module=f"instructor.v2.providers.{handler or owner.value}.handlers" if supported else None,
        supported_modes=supported,
        unsupported_modes=tuple(m for m in checked if m not in supported),
        legacy_modes=_legacy_modes(owner, provider, sdk, supported),
        from_function=factory,
        client_module=module,
        sdk_module=sdk,
        provider_string=_EXAMPLES[aliases[-1]] if basic else None,
        basic_modes=basic,
        async_modes=basic,
        missing_sdk_message=missing,
    )


# Gateways use the OpenAI SDK. Some native SDKs share only its chat protocol.
_gateway = partial(_spec, sdk="openai", supported=PARALLEL_CHAT, client="openai", handler="openai", checked=_OPENAI)
_native_chat = partial(_spec, basic=_BASIC, handler="openai")

_BUILTINS = (
    *(_gateway(p, supported=endpoint.modes) for p, endpoint in OPENAI_ENDPOINTS.items()),
    _spec(Provider.OPENAI, "openai", _OPENAI, basic=_BASIC),
    *map(_gateway, (Provider.ANYSCALE, Provider.TOGETHER, Provider.DATABRICKS)),
    _gateway(Provider.DEEPSEEK, handler="deepseek"),
    _gateway(Provider.OPENROUTER, client="openrouter"),
    _spec(Provider.ANTHROPIC, "anthropic", _ANTHROPIC, checked=PARALLEL_CHAT, basic=(Mode.TOOLS, Mode.JSON_SCHEMA)),
    _spec(Provider.GENAI, "google.genai", _GENAI, checked=(Mode.JSON_SCHEMA, Mode.RESPONSES_TOOLS), basic=_GENAI[:2]),
    _spec(Provider.GENERATIVE_AI, "google.genai", (), checked=(), canonical=Provider.GENAI),
    _spec(Provider.GEMINI, "google.genai", _GENAI, canonical=Provider.GENAI),
    _spec(Provider.COHERE, "cohere", basic=_BASIC),
    _spec(Provider.PERPLEXITY, "openai", (Mode.MD_JSON,), checked=(Mode.JSON, *STRUCTURED_CHAT, Mode.RESPONSES_TOOLS)),
    _spec(Provider.XAI, "xai_sdk", STRUCTURED_CHAT, basic=_BASIC, missing="Missing optional dependency `xai-sdk`"),
    _native_chat(Provider.GROQ, "groq", CHAT),
    _spec(Provider.MISTRAL, "mistralai", basic=_BASIC),
    _native_chat(Provider.FIREWORKS, "fireworks", CHAT),
    _native_chat(Provider.CEREBRAS, "cerebras.cloud.sdk", PARALLEL_CHAT, missing="cerebras is not installed"),
    _spec(Provider.WRITER, "writerai", basic=_BASIC, missing="writer-sdk is not installed"),
    _spec(Provider.BEDROCK, "botocore", _BEDROCK, basic=_BEDROCK),
    _spec(Provider.VERTEXAI, "google.genai", _GENAI, canonical=Provider.GENAI),
    _spec(Provider.AZURE_OPENAI, "openai", _OPENAI, basic=_BASIC, canonical=Provider.OPENAI, client="azure"),
    _spec(Provider.OLLAMA, "openai", (), checked=(), canonical=Provider.OPENAI),
    _spec(Provider.LITELLM, None, (), checked=()),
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


def _factory_export(
    module: dict, name: str, core: Iterable[str], available: Callable[[str | None], bool] = lambda _: True
) -> object:
    """V2 exposes every factory. The root checks only the SDKs needed for this lookup."""
    if name == "__all__":
        available = cache(available)
        module[name] = exports = [*core, *(n for n, s in FACTORIES.items() if available(s.sdk_module))]
        return exports
    spec = FACTORIES.get(name)
    return _export(module, name, spec.client_module if spec and available(spec.sdk_module) else None)
