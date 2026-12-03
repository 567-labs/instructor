"""Single source of truth for v2 provider capabilities and public bindings."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from instructor.v2.core.mode import DEPRECATED_TO_CORE, Mode
from instructor.v2.core.providers import Provider, provider_from_mode
from instructor.v2.core.openai_endpoints import OPENAI_ENDPOINTS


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


_BASIC = (Mode.TOOLS, Mode.JSON_SCHEMA, Mode.MD_JSON)
_PARALLEL = (*_BASIC, Mode.PARALLEL_TOOLS)
_OPENAI = (
    Mode.TOOLS,
    Mode.JSON,
    Mode.JSON_SCHEMA,
    Mode.MD_JSON,
    Mode.PARALLEL_TOOLS,
    Mode.RESPONSES_TOOLS,
)
_BEDROCK = (Mode.TOOLS, Mode.TOOLS_STRICT, Mode.JSON_SCHEMA, Mode.MD_JSON)
_GENAI = (Mode.TOOLS, Mode.JSON)


_LEGACY: dict[Provider, dict[Mode, Mode]] = {}
for _old, _new in DEPRECATED_TO_CORE.items():
    _owner = provider_from_mode(_old, Provider.UNKNOWN)
    _LEGACY.setdefault(_owner, {})[_old] = _new


def _spec(
    provider: Provider,
    sdk: str | None,
    supported: tuple[Mode, ...] = _BASIC,
    unsupported: tuple[Mode, ...] = (Mode.PARALLEL_TOOLS, Mode.RESPONSES_TOOLS),
    *,
    aliases: tuple[str, ...] = (),
    canonical: Provider | None = None,
    client: str | None = None,
    handler: str | None = None,
    provider_string: str | None = None,
    basic: tuple[Mode, ...] = (),
    missing_sdk_message: str | None = None,
) -> ProviderSpec:
    name = "azure" if provider is Provider.AZURE_OPENAI else provider.value
    factory = client or (name if supported else None)
    # OpenAI gateways accept generic legacy modes only for supported targets.
    legacy = {}
    if sdk == "openai":
        legacy = {
            old: new
            for old, new in _LEGACY[Provider.UNKNOWN].items()
            if new in supported
        }
    owner = Provider.GENAI if provider is Provider.GENERATIVE_AI else provider
    legacy.update(_LEGACY.get(owner, {}))
    return ProviderSpec(
        provider=provider,
        canonical_provider=canonical or provider,
        aliases=aliases or (provider.value,),
        handler_module=f"instructor.v2.providers.{handler or name}.handlers"
        if supported
        else None,
        supported_modes=supported,
        unsupported_modes=unsupported,
        legacy_modes=MappingProxyType(legacy),
        from_function=f"from_{name}" if factory else None,
        client_module=f"instructor.v2.providers.{factory}.client" if factory else None,
        sdk_module=sdk,
        provider_string=provider_string,
        basic_modes=basic,
        async_modes=basic,
        missing_sdk_message=missing_sdk_message,
    )


def _gateway(
    provider: Provider, modes: tuple[Mode, ...] = _OPENAI[:-1]
) -> ProviderSpec:
    return _spec(
        provider,
        "openai",
        modes,
        tuple(m for m in _OPENAI if m not in modes),
        client="openai",
        handler="openai",
    )


PROVIDER_SPECS: Mapping[Provider, ProviderSpec] = MappingProxyType(
    {
        spec.provider: spec
        for spec in (
            *(_gateway(p, endpoint.modes) for p, endpoint in OPENAI_ENDPOINTS.items()),
            _spec(
                Provider.OPENAI,
                "openai",
                _OPENAI,
                (),
                provider_string="openai/gpt-6-luna",
                basic=_BASIC,
            ),
            _gateway(Provider.ANYSCALE),
            _gateway(Provider.TOGETHER),
            _gateway(Provider.DATABRICKS),
            _gateway(Provider.DEEPSEEK),
            _spec(Provider.OPENROUTER, "openai", _PARALLEL, (Mode.RESPONSES_TOOLS,)),
            _spec(
                Provider.ANTHROPIC,
                "anthropic",
                (Mode.TOOLS, Mode.JSON, Mode.JSON_SCHEMA, Mode.PARALLEL_TOOLS),
                (Mode.MD_JSON,),
                provider_string="anthropic/claude-haiku-5-5",
                basic=(Mode.TOOLS, Mode.JSON_SCHEMA),
            ),
            _spec(
                Provider.GENAI,
                "google.genai",
                _GENAI,
                (Mode.JSON_SCHEMA, Mode.MD_JSON, Mode.PARALLEL_TOOLS),
                aliases=("google",),
                provider_string="google/gemini-3.5-flash",
                basic=_GENAI,
            ),
            _spec(
                Provider.GENERATIVE_AI, "google.genai", (), (), canonical=Provider.GENAI
            ),
            _spec(
                Provider.GEMINI,
                "google.generativeai",
                (Mode.TOOLS, Mode.MD_JSON),
                (
                    Mode.JSON,
                    Mode.JSON_SCHEMA,
                    Mode.PARALLEL_TOOLS,
                    Mode.RESPONSES_TOOLS,
                ),
            ),
            _spec(
                Provider.COHERE,
                "cohere",
                provider_string="cohere/command-a-03-2025",
                basic=_BASIC,
            ),
            _spec(
                Provider.PERPLEXITY,
                "openai",
                (Mode.MD_JSON,),
                (
                    Mode.JSON,
                    Mode.TOOLS,
                    Mode.JSON_SCHEMA,
                    Mode.PARALLEL_TOOLS,
                    Mode.RESPONSES_TOOLS,
                ),
            ),
            _spec(
                Provider.XAI,
                "xai_sdk",
                _PARALLEL,
                (Mode.RESPONSES_TOOLS,),
                provider_string="xai/grok-4.20-reasoning",
                basic=_BASIC,
            ),
            _spec(
                Provider.GROQ,
                "groq",
                handler="openai",
                provider_string="groq/llama-3.3-70b-versatile",
                basic=_BASIC,
            ),
            _spec(
                Provider.MISTRAL,
                "mistralai",
                provider_string="mistral/ministral-8b-latest",
                basic=_BASIC,
            ),
            _spec(
                Provider.FIREWORKS,
                "fireworks",
                handler="openai",
                provider_string="fireworks/accounts/fireworks/models/kimi-k2p5",
                basic=_BASIC,
            ),
            _spec(
                Provider.CEREBRAS,
                "cerebras.cloud.sdk",
                _PARALLEL,
                (Mode.RESPONSES_TOOLS,),
                handler="openai",
                provider_string="cerebras/gpt-oss-120b",
                basic=_BASIC,
                missing_sdk_message="cerebras is not installed",
            ),
            _spec(
                Provider.WRITER,
                "writerai",
                provider_string="writer/palmyra-x5",
                basic=_BASIC,
            ),
            _spec(
                Provider.BEDROCK,
                "botocore",
                _BEDROCK,
                provider_string="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
                basic=_BEDROCK,
            ),
            _spec(
                Provider.VERTEXAI,
                "vertexai",
                (Mode.TOOLS, Mode.MD_JSON, Mode.PARALLEL_TOOLS),
                (Mode.JSON, Mode.JSON_SCHEMA, Mode.RESPONSES_TOOLS),
            ),
            _spec(
                Provider.AZURE_OPENAI,
                "openai",
                _OPENAI,
                (),
                aliases=("azure", "azure_openai"),
                canonical=Provider.OPENAI,
                handler="openai",
                provider_string="azure_openai/gpt-4o-mini",
                basic=_BASIC,
            ),
            _spec(Provider.OLLAMA, "openai", (), (), canonical=Provider.OPENAI),
            _spec(Provider.LITELLM, None, (), (), client="litellm"),
        )
    }
)

ALIAS_TO_PROVIDER: Mapping[str, Provider] = MappingProxyType(
    {
        alias: provider
        for provider, spec in PROVIDER_SPECS.items()
        for alias in spec.aliases
    }
)

PUBLIC_FACTORY_ATTRS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        spec.from_function: (spec.client_module, spec.from_function)
        for spec in PROVIDER_SPECS.values()
        if spec.from_function is not None and spec.client_module is not None
    }
)

HANDLER_SPECS: Mapping[Provider, tuple[str, tuple[Mode, ...]]] = MappingProxyType(
    {
        provider: (spec.handler_module, spec.supported_modes)
        for provider, spec in PROVIDER_SPECS.items()
        if spec.handler_module is not None and spec.supported_modes
    }
)
