"""Endpoint and capability declarations for OpenAI-compatible chat providers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlsplit

from instructor.models import _ChatNone, _LegacyChat, _policies, _ResponsesFunction, _ResponsesText, _RetiredText
from instructor.v2.core.providers import Mode, Provider


@dataclass(frozen=True)
class OpenAIEndpoint:
    base_url: str
    key_variables: tuple[str, ...]
    modes: tuple[Mode, ...]
    default_mode: Mode = Mode.TOOLS


CHAT = (Mode.TOOLS, Mode.JSON, Mode.JSON_SCHEMA, Mode.MD_JSON)
PARALLEL_CHAT = (*CHAT, Mode.PARALLEL_TOOLS)
STRUCTURED_CHAT = (Mode.TOOLS, Mode.JSON_SCHEMA, Mode.MD_JSON, Mode.PARALLEL_TOOLS)

OPENAI_ENDPOINTS = {
    Provider.ZHIPUAI: OpenAIEndpoint(
        "https://open.bigmodel.cn/api/paas/v4/", ("ZHIPUAI_API_KEY", "BIGMODEL_API_KEY"), PARALLEL_CHAT
    ),
    Provider.ZAI: OpenAIEndpoint("https://api.z.ai/api/paas/v4/", ("ZAI_API_KEY",), PARALLEL_CHAT),
    Provider.HUBRIS: OpenAIEndpoint("https://api.hubris.pro/v1", ("HUBRIS_API_KEY",), STRUCTURED_CHAT),
    Provider.ATLASCLOUD: OpenAIEndpoint("https://api.atlascloud.ai/v1", ("ATLASCLOUD_API_KEY",), STRUCTURED_CHAT),
    Provider.REQUESTY: OpenAIEndpoint("https://router.requesty.ai/v1", ("REQUESTY_API_KEY",), STRUCTURED_CHAT),
    Provider.SARVAM: OpenAIEndpoint("https://api.sarvam.ai/v2", ("SARVAM_API_KEY",), CHAT, Mode.MD_JSON),
    Provider.ORCAROUTER: OpenAIEndpoint("https://api.orcarouter.ai/v1", ("ORCAROUTER_API_KEY",), STRUCTURED_CHAT),
    Provider.MINIMAX: OpenAIEndpoint("https://api.minimax.io/v1", ("MINIMAX_API_KEY",), (Mode.TOOLS, Mode.MD_JSON)),
    Provider.MANIFEST: OpenAIEndpoint(
        "https://app.manifest.build/v1", ("MANIFEST_API_KEY",), (Mode.TOOLS, Mode.JSON, Mode.MD_JSON)
    ),
}

ENDPOINT_HOSTS = {urlsplit(endpoint.base_url).hostname: provider for provider, endpoint in OPENAI_ENDPOINTS.items()}
ENDPOINT_HOSTS.update({"api.hubris.pw": Provider.HUBRIS, "x.ai": Provider.XAI})


# Prefer Azure over OpenAI and specific Google services over the parent domain.
LEGACY_HOST_NAMES = {
    "azure": Provider.AZURE_OPENAI,
    **{p.value: p for p in Provider if p not in OPENAI_ENDPOINTS and p not in (Provider.GOOGLE, Provider.UNKNOWN)},
    "google": Provider.GOOGLE,
}


def endpoint_providers(mode: Mode) -> list[Provider]:
    return [provider for provider, endpoint in OPENAI_ENDPOINTS.items() if mode in endpoint.modes]


# The fallback covers unknown snapshots and custom model IDs.
# A dated release inherits its family's documented tool support.
_Protocol = Literal["chat", "chat_none", "responses", "responses_function"]
_PROTOCOLS: dict[str, _Protocol] = _policies(
    "openai",
    {
        "chat_none": Literal[_ChatNone, _LegacyChat],
        "responses": Literal[_ResponsesText, _RetiredText],
        "responses_function": _ResponsesFunction,
    },
)
_SNAPSHOT = re.compile(r"-\d{4}-\d{2}-\d{2}\Z")


def _protocol(model: str | None) -> _Protocol:
    if not isinstance(model, str):
        return "chat"
    if route := _PROTOCOLS.get(model):
        return route
    return _PROTOCOLS.get(model[:-11], "chat") if _SNAPSHOT.search(model) else "chat"


def prefer_responses(model: str | None, client: Any) -> bool:
    if _protocol(model) in ("chat", "chat_none"):
        return False
    host = getattr(getattr(client, "base_url", None), "host", None)
    return isinstance(host, str) and (host == "api.openai.com" or host.endswith(".api.openai.com"))


def chat_defaults(options: dict[str, Any], structured: bool = True) -> None:
    """Use current Chat fields for known models. Explicit native settings win."""
    if _protocol(options.get("model")) != "chat_none":
        return
    if structured and "max_tokens" in options:
        options.setdefault("max_completion_tokens", options.pop("max_tokens"))
    if options.get("tools") or "temperature" in options or "top_p" in options:
        options.setdefault("reasoning_effort", "none")
