"""Tests for v2 mode registry."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from typing import Any, cast

import pytest
from hypothesis import given, strategies as st

from instructor import Mode
from instructor.v2 import Provider, mode_registry
from instructor.v2.core.decorators import register_mode_handler
from instructor.v2.core.protocols import ReaskHandler, RequestHandler
from instructor.v2.core.providers import get_provider
from instructor.v2.core.registry import ModeRegistry


@pytest.fixture
def decorator_registry(monkeypatch: pytest.MonkeyPatch) -> ModeRegistry:
    registry = ModeRegistry()
    monkeypatch.setattr("instructor.v2.core.decorators.mode_registry", registry)
    return registry


@pytest.mark.parametrize("explicit_mode", [True, False])
def test_registry_registration(decorator_registry: ModeRegistry, explicit_mode: bool):
    """Test basic registration."""

    @register_mode_handler(Provider.DEEPSEEK, Mode.JSON)
    class TestHandler:
        if explicit_mode:
            mode = Mode.TOOLS

        def prepare_request(self, response_model, kwargs):
            return response_model, kwargs

        def handle_reask(self, kwargs, _response, _exception):
            return kwargs

        def parse_response(self, _response, response_model, **_kwargs):
            return response_model()

    key = Provider.DEEPSEEK, Mode.JSON
    assert decorator_registry.is_registered(*key)
    request = cast(RequestHandler, decorator_registry.get_handler(*key, "request"))
    reask = cast(ReaskHandler, decorator_registry.get_handler(*key, "reask"))
    assert getattr(cast(Any, request).__self__, "mode", None) is (Mode.JSON if explicit_mode else None)
    assert request(None, {"n": 2}) == (None, {"n": 2})
    assert reask({"n": 3}, None, ValueError()) == {"n": 3}
    assert callable(decorator_registry.get_handler(*key, "response"))


@given(st.booleans(), st.sampled_from([Mode.TOOLS, Mode.JSON, Mode.RESPONSES_TOOLS]), st.text())
def test_registration_preserves_constructor_type_errors(required_mode, selected, reason):
    """d44e7395. Binding a mode must never retry a failed constructor without it."""
    attempts: list[Mode | None] = []
    error = TypeError(reason)

    class RequiredModeHandler:
        def __init__(self, *, mode: Mode) -> None:
            attempts.append(mode)
            raise error

    class OptionalModeHandler:
        def __init__(self, *, mode: Mode | None = None) -> None:
            attempts.append(mode)
            raise error

    handler_class = RequiredModeHandler if required_mode else OptionalModeHandler

    with pytest.raises(TypeError) as exc_info:
        register_mode_handler(Provider.DEEPSEEK, selected)(handler_class)
    assert exc_info.value is error
    assert attempts == [selected]


def test_registry_not_registered():
    """Test error when mode not registered."""
    with pytest.raises(KeyError, match="not registered"):
        mode_registry.get_handlers(Provider.GEMINI, Mode.JSON_SCHEMA)


@pytest.mark.parametrize("replace", [False, True])
def test_get_handlers_concurrent_first_access_does_not_race(replace: bool):
    """#2422. In-flight imports run once, stay discoverable and cannot undo a registration."""
    registry = ModeRegistry()
    key = Provider.DEEPSEEK, Mode.TOOLS
    expected = mode_registry.get_handlers(Provider.OPENAI, Mode.TOOLS)
    ready, resume, start = Event(), Event(), Barrier(8, timeout=5)
    loads = []

    def load():
        loads.append(1)
        ready.set()
        assert resume.wait(5)
        return mode_registry.get_handlers(Provider.OPENAI, Mode.TOOLS)

    def lookup():
        start.wait()
        return registry.get_handlers(*key)

    registry.register_lazy(*key, load)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(lookup) for _ in range(8)]
        try:
            assert ready.wait(5)
            assert registry.is_registered(*key) and key in registry.list_modes()
            if replace:
                registry.register(*key, expected.request_handler, expected.reask_handler, expected.response_parser)
                expected = registry.get_handlers(*key)
        finally:
            resume.set()
        assert all(f.result(timeout=5) is expected for f in futures)
    assert loads == [1]
    assert registry.get_handlers(*key) is expected


@given(st.integers(0, 8))
def test_failed_lazy_loader_remains_retryable(failures: int):
    """40fc8c8e. Only a successful load consumes its registration."""
    registry = ModeRegistry()
    key = Provider.DEEPSEEK, Mode.TOOLS
    ready = mode_registry.get_handlers(Provider.OPENAI, Mode.TOOLS)
    attempts = 0

    def load():
        nonlocal attempts
        attempts += 1
        if attempts <= failures:
            raise RuntimeError("transient import failure")
        return ready

    registry.register_lazy(*key, load)
    for _ in range(failures):
        with pytest.raises(RuntimeError, match="transient import failure"):
            registry.get_handlers(*key)
        assert registry.is_registered(*key)
    assert registry.get_handlers(*key) is registry.get_handlers(*key) is ready
    assert attempts == failures + 1


def test_opaque_handler_signature_constructs_with_requested_mode(monkeypatch):
    from instructor.v2.providers.openai.handlers import OpenAIJSONHandler

    calls = []

    class OpaqueHandler(OpenAIJSONHandler):
        __signature__ = object()

        def __init__(self, *, mode):
            calls.append(mode)
            self.mode = mode

    registered = []
    monkeypatch.setattr(mode_registry, "register", lambda **kwargs: registered.append(kwargs))
    assert register_mode_handler(Provider.OPENAI, Mode.JSON)(OpaqueHandler) is OpaqueHandler
    assert calls == [Mode.JSON]
    assert registered[0]["request_handler"].__self__.mode == Mode.JSON


def test_all_aliases_register_once_and_can_be_replaced(monkeypatch):
    from instructor.v2.core.errors import ConfigurationError
    from instructor.v2.core.provider_specs import PROVIDER_SPECS
    from instructor.v2.core.providers import normalize_mode_for_provider

    monkeypatch.setattr(Mode, "warn_deprecated_mode", lambda _mode: None)
    ready = mode_registry.get_handlers(Provider.OPENAI, Mode.TOOLS)
    for spec in PROVIDER_SPECS.values():
        provider = spec.provider
        for valid in spec.supported_modes:
            assert normalize_mode_for_provider(valid, provider) is valid
        for alias, mode in spec.legacy_modes.items():
            registry = ModeRegistry()
            registry.register_lazy(provider, alias, lambda: ready)
            assert registry.is_registered(provider, alias)
            assert registry.list_modes() == [(provider, mode)]
            with pytest.raises(ConfigurationError, match="already registered"):
                registry.register_lazy(provider, mode, lambda: ready)
            assert registry.get_handlers(provider, alias) is ready
            registry.register(provider, alias, ready.request_handler, ready.reask_handler, ready.response_parser)
            changed = registry.get_handlers(provider, mode)
            assert changed is not ready and changed is registry.get_handlers(provider, alias)


@given(
    st.sampled_from(list(Provider)),
    st.sampled_from(("api.openai.com", "sample.invalid", "generative-ai.googleapis.com")),
)
def test_provider_detection_ignores_url_credentials_query_and_fragment(token, host):
    name = token.value
    expected = get_provider(f"https://{host}/v1")
    assert get_provider(f"https://{name}:secret@{host}/v1?provider={name}#{name}") is expected
    assert get_provider(f"https://sample.invalid/proxy/anthropic?provider={name}") is Provider.ANTHROPIC
