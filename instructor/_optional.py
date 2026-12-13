"""Import a feature dependency only when it is used."""

import sys
from contextlib import AbstractContextManager, closing, nullcontext
from importlib import import_module, util
from types import ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import anthropic as anthropic
    import botocore.client as bedrock  # noqa: F401
    import cohere as cohere
    import openai as openai
    import pydantic as pydantic
    import tenacity as tenacity
    import xai_sdk.aio.client as async_xai  # noqa: F401
    import xai_sdk.sync.client as xai  # noqa: F401
    from google import genai as genai


_SDK_MODULES = {
    "openai": "openai",
    "anthropic": "anthropic",
    "cohere": "cohere",
    "genai": "google.genai",
    "bedrock": "botocore.client",
    "xai": "xai_sdk.sync.client",
    "async_xai": "xai_sdk.aio.client",
}


def loaded_type(module: str, name: str) -> type | tuple[()]:
    """An SDK instance already has its class loaded. An absent class matches nothing."""
    return getattr(sys.modules.get(module), name, ())


def _is_missing(module: str, error: ImportError) -> bool:
    return error.name is None or module == error.name or module.startswith(error.name + ".")


def _available(sdk: str | None) -> bool:
    if sdk is None:
        return True
    sdk = {"cerebras.cloud.sdk": "cerebras", "botocore": "boto3"}.get(sdk, sdk)
    if sdk in sys.modules:
        return sys.modules[sdk] is not None
    try:
        return util.find_spec(sdk) is not None
    except ModuleNotFoundError as exc:
        if not _is_missing(sdk, exc):
            raise  # A broken transport is different from an absent namespace.
        return False


def sdk_attribute(binding: str, *, required: str | None = None) -> Any:
    """Look up an optional SDK export without concealing named dependency failures."""
    module, _, attr = binding.partition(":")
    try:
        sdk = __import__(module, fromlist=(attr or "__name__",))
    except ImportError as exc:
        if not _is_missing(module, exc):
            raise
        if required is not None:
            raise ImportError(required) from exc
        return None
    value = getattr(sdk, attr, None) if attr else sdk
    if value is None and required is not None:
        raise ImportError(required)
    return value


def require(name: str, extra: str) -> ModuleType:
    try:
        return import_module(name)
    except ModuleNotFoundError as exc:
        if not exc.name or not _is_missing(name, exc):
            raise
        raise ImportError(f"Install 'instructor[{extra}]' to use {name}.") from exc


def _managed(resource: Any) -> AbstractContextManager[Any]:
    """Own short-lived SDK clients and responses, including pre-context-manager SDK versions."""
    if isinstance(resource, AbstractContextManager):
        return resource
    return closing(resource) if callable(getattr(resource, "close", None)) else nullcontext(resource)


def __getattr__(name: str) -> ModuleType:
    # Runtime annotation resolution may request SDK types without constructing a client.
    if name in ("tenacity", "pydantic"):
        globals()[name] = dependency = import_module(name)
        return dependency
    if name not in _SDK_MODULES:
        raise AttributeError(name)
    extra = "google-genai" if name == "genai" else name.removeprefix("async_")
    return require(_SDK_MODULES[name], extra)
