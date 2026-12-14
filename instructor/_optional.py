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
    **{name: (name, name) for name in ("openai", "anthropic", "cohere")},
    "genai": ("google.genai", "google-genai"),
    "bedrock": ("botocore.client", "bedrock"),
    "xai": ("xai_sdk.sync.client", "xai"),
    "async_xai": ("xai_sdk.aio.client", "xai"),
}


def loaded_type(module: str, name: str) -> type | tuple[()]:
    """An SDK instance already has its class loaded. An absent class matches nothing."""
    return getattr(sys.modules.get(module), name, ())


def _check_import_error(module: str, error: ImportError) -> None:
    """Propagate named failures outside the requested module and its parents."""
    if error.name not in (None, module) and not module.startswith(f"{error.name}."):
        raise error


def _available(sdk: str | None) -> bool:
    if sdk is None:
        return True
    sdk = {"cerebras.cloud.sdk": "cerebras", "botocore": "boto3"}.get(sdk, sdk)
    if sdk in sys.modules:
        return sys.modules[sdk] is not None
    try:
        return util.find_spec(sdk) is not None
    except ModuleNotFoundError as exc:
        _check_import_error(sdk, exc)
        return False


def sdk_attribute(binding: str, *, required: str | None = None) -> Any:
    """Look up an optional SDK export without concealing named dependency failures."""
    module, _, attr = binding.partition(":")
    error = None
    try:
        sdk = __import__(module, fromlist=(attr or "__name__",))
        value = getattr(sdk, attr, None) if attr else sdk
    except ImportError as exc:
        _check_import_error(module, exc)
        error, value = exc, None
    if value is None and required is not None:
        raise ImportError(required) from error
    return value


def install_hint(extra: str) -> str:
    return f'Install it with `uv pip install "instructor[{extra}]"`.'


def require(name: str, extra: str) -> ModuleType:
    try:
        return import_module(name)
    except ModuleNotFoundError as exc:
        if not exc.name:
            raise
        _check_import_error(name, exc)
        raise ImportError(f"{name} is required. {install_hint(extra)}") from exc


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
    return require(*_SDK_MODULES[name])
