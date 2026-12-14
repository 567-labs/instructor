"""Lazy registry of provider and mode handlers."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from types import MethodType
from typing import Any, cast

from instructor.v2.core.handler import CompletionHandler
from instructor.v2.core.messages import isolate_retry_kwargs
from instructor.v2.core.protocols import (
    AsyncStreamExtractor,
    MessageConverter,
    Payload,
    ReaskHandler,
    Request,
    RequestHandler,
    ResponseParser,
    StreamExtractor,
    TemplateHandler,
    TypeForm,
)
from instructor.v2.core.provider_specs import HANDLER_SPECS, PROVIDER_SPECS
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.core.response_model import prepare_response_model
from instructor.v2.core.utils import reject_async_validators

_Primary = RequestHandler | ReaskHandler | ResponseParser
_Handler = _Primary | StreamExtractor | AsyncStreamExtractor | MessageConverter | TemplateHandler
_HANDLER_ATTRS = {
    "request": "request_handler",
    "reask": "reask_handler",
    "response": "response_parser",
    "stream": "stream_extractor",
    "stream_async": "stream_extractor_async",
    "message": "message_converter",
    "template": "template_handler",
}


def normalize_mode(provider: Provider, mode: Mode) -> Mode:
    """Normalize backwards-compatible provider-specific aliases to core modes."""
    spec = PROVIDER_SPECS.get(provider)
    normalized = spec.legacy_modes.get(mode, mode) if spec is not None else mode
    if normalized is not mode:
        Mode.warn_deprecated_mode(mode)
    return normalized


def bound_decoder(parser: ResponseParser) -> CompletionHandler | None:
    """Only bypass the public parser when its owner uses the built-in implementation."""
    if isinstance(parser, MethodType) and parser.__func__ is CompletionHandler.parse_response:
        return cast(CompletionHandler, parser.__self__)
    return None


@dataclass
class ModeHandlers:
    """Collection of handlers for a specific mode."""

    request_handler: RequestHandler
    reask_handler: ReaskHandler
    response_parser: ResponseParser
    stream_extractor: StreamExtractor | None = None
    stream_extractor_async: AsyncStreamExtractor | None = None
    message_converter: MessageConverter | None = None
    template_handler: TemplateHandler | None = None
    supports_schema_strict: bool = False

    @classmethod
    def _bind(cls, handler: Any) -> ModeHandlers:
        return cls(
            request_handler=handler.prepare_request,
            reask_handler=handler.handle_reask,
            response_parser=handler.parse_response,
            stream_extractor=getattr(handler, "extract_streaming_json", None),
            stream_extractor_async=getattr(handler, "extract_streaming_json_async", None),
            message_converter=getattr(handler, "convert_messages", None),
            template_handler=getattr(handler, "apply_templates", None),
            supports_schema_strict=getattr(handler, "supports_schema_strict", False),
        )

    def prepare(self, model: TypeForm[Any] | None, kwargs: Payload, parallel: bool) -> Request:
        """Normalize once, preserving the member types of parallel tool requests."""
        if parallel:
            reject_async_validators(model)
        else:
            model = prepare_response_model(model)
        detect = bool(kwargs.get("autodetect_images"))
        prepared, request = self.request_handler(response_model=model, kwargs=isolate_retry_kwargs(kwargs))
        if prepared is not model and not parallel:
            reject_async_validators(prepared)
        request.pop("autodetect_images", None)
        if self.message_converter and "messages" in request:
            request["messages"] = self.message_converter(request["messages"], autodetect_images=detect)
        return prepared, request


class ModeRegistry:
    """Register, replace and resolve provider/mode handlers on demand."""

    def __init__(self) -> None:
        self._handlers: dict[tuple[Provider, Mode], ModeHandlers] = {}
        self._lazy_loaders: dict[tuple[Provider, Mode], str | Callable[[], ModeHandlers]] = {}
        # Imports may load another provider on the same thread.
        self._lazy_load_lock = threading.RLock()
        self._registration_lock = threading.Lock()

    def register(
        self,
        provider: Provider,
        mode: Mode,
        request_handler: RequestHandler,
        reask_handler: ReaskHandler,
        response_parser: ResponseParser,
        stream_extractor: StreamExtractor | None = None,
        stream_extractor_async: AsyncStreamExtractor | None = None,
        message_converter: MessageConverter | None = None,
        template_handler: TemplateHandler | None = None,
        supports_schema_strict: bool = False,
    ) -> None:
        """Publish a new handler bundle, replacing a previous registration."""
        handlers = ModeHandlers(
            request_handler,
            reask_handler,
            response_parser,
            stream_extractor,
            stream_extractor_async,
            message_converter,
            template_handler,
            supports_schema_strict,
        )
        key = provider, normalize_mode(provider, mode)
        with self._registration_lock:
            self._handlers[key] = handlers
            self._lazy_loaders.pop(key, None)

    def register_lazy(self, provider: Provider, mode: Mode, loader: Callable[[], ModeHandlers]) -> None:
        """Add a loader without importing the SDK. Duplicate keys are rejected."""
        from instructor.v2.core.errors import ConfigurationError

        key = provider, normalize_mode(provider, mode)
        with self._registration_lock:
            if key in self._lazy_loaders or key in self._handlers:
                raise ConfigurationError(f"Mode {key} is already registered")
            self._lazy_loaders[key] = loader

    def get_handlers(self, provider: Provider, mode: Mode) -> ModeHandlers:
        """Return the effective handlers. Failed imports remain retryable."""
        # Registrations are canonical. Resolve aliases only on a direct miss.
        handler = self._handlers.get((provider, mode))
        if handler is not None:
            return handler
        key = (provider, normalize_mode(provider, mode))
        with self._lazy_load_lock:
            loader = self._lazy_loaders.get(key)
            if loader is not None:
                # Imports and custom loaders may register handlers, even on another thread.
                loaded = _lazy_handler_loader(loader, *key) if isinstance(loader, str) else loader()
                with self._registration_lock:
                    self._handlers.setdefault(key, loaded)
                    self._lazy_loaders.pop(key, None)
            if key not in self._handlers:
                raise KeyError(f"Mode {key} is not registered. Available modes: {self.list_modes()}")
            return self._handlers[key]

    def get_handler(self, provider: Provider, mode: Mode, handler_type: str = "request") -> _Handler:
        """Look up a single callback by name."""
        handlers = self.get_handlers(provider, mode)

        attr_name = _HANDLER_ATTRS.get(handler_type)
        if attr_name is None:
            raise ValueError(f"Invalid handler_type: {handler_type}. Expected one of {tuple(_HANDLER_ATTRS)}")
        handler = getattr(handlers, attr_name)
        if handler is None:
            raise KeyError(f"No {attr_name} registered for {provider}, {mode}")
        return handler

    def is_registered(self, provider: Provider, mode: Mode) -> bool:
        """Check eager and lazy registrations without loading an SDK."""
        key = (provider, normalize_mode(provider, mode))
        return key in self._lazy_loaders or key in self._handlers

    def _keys(self) -> set[tuple[Provider, Mode]]:
        with self._registration_lock:
            return self._lazy_loaders.keys() | self._handlers.keys()

    def get_modes_for_provider(self, provider: Provider) -> list[Mode]:
        """List a provider's registered modes, sorted by value."""
        return sorted((m for p, m in self._keys() if p == provider), key=lambda m: m.value)

    def get_providers_for_mode(self, mode: Mode) -> list[Provider]:
        """List providers for a mode, sorted by value."""
        return sorted((p for p, m in self._keys() if m == mode), key=lambda p: p.value)

    def list_modes(self) -> list[tuple[Provider, Mode]]:
        """List registered pairs without resolving lazy handlers."""
        return sorted(self._keys(), key=lambda m: (m[0].value, m[1].value))

    def get_handler_class(self, provider: Provider, mode: Mode) -> type | None:
        """Resolve the request handler's class, if registered as a bound method."""
        if not self.is_registered(provider, mode):
            return None
        handler = self.get_handlers(provider, mode).request_handler
        owner = getattr(handler, "__self__", None)
        return owner.__class__ if owner is not None else None


mode_registry = ModeRegistry()
# LiteLLM supplies a completion function without a client.responses endpoint.
_NO_ENDPOINT = {(Provider.LITELLM, Mode.RESPONSES_TOOLS)}


def client_modes(provider: Provider) -> list[Mode]:
    """List usable modes without loading an SDK, including custom registrations."""
    spec = PROVIDER_SPECS.get(provider)
    modes = mode_registry.get_modes_for_provider(spec.client_provider if spec else provider)
    return [m for m in modes if (provider, m) not in _NO_ENDPOINT]


def require_mode(provider: Provider, mode: Mode) -> Mode:
    """Resolve the client's registry key without importing its SDK or handlers."""
    spec = PROVIDER_SPECS.get(provider)
    owner = spec.client_provider if spec else provider
    resolved = normalize_mode(owner, mode)
    if (provider, resolved) in _NO_ENDPOINT or not mode_registry.is_registered(owner, resolved):
        from instructor.v2.core.errors import ModeError

        raise ModeError(mode.value, provider.value, [m.value for m in client_modes(provider)])
    return resolved


_DEFAULT_HANDLER_SPECS = HANDLER_SPECS


def _lazy_handler_loader(module_path: str, provider: Provider, mode: Mode) -> ModeHandlers:
    module = __import__(module_path, fromlist=["__name__"])
    # Extension modules can still register during import.
    if handlers := mode_registry._handlers.get((provider, mode)):
        return handlers
    return ModeHandlers._bind(module._HANDLERS[mode]())


def _register_default_lazy_handlers() -> None:
    """Seed canonical keys without constructing a closure or importing a module per pair."""
    with mode_registry._registration_lock:
        registered = mode_registry._handlers.keys() | mode_registry._lazy_loaders.keys()
        mode_registry._lazy_loaders.update(
            ((p, m), module)
            for p, (module, modes) in _DEFAULT_HANDLER_SPECS.items()
            for m in modes
            if (p, m) not in registered
        )


_register_default_lazy_handlers()
