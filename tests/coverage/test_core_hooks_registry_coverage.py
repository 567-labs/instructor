"""Behavior tests for v2 hook, registry, and provider edge cases."""

from __future__ import annotations

import traceback
import warnings
from functools import wraps
from typing import Any, cast

import pytest
from hypothesis import given, strategies as st

from instructor.v2.core import registry as registry_module
from instructor.v2.core.errors import ConfigurationError
from instructor.v2.core.hooks import HookName, Hooks
from instructor.v2.core.mode import Mode, reset_deprecated_mode_warnings
from instructor.v2.core.providers import Provider, get_provider, normalize_mode_for_provider, provider_from_mode
from instructor.v2.core.registry import ModeHandlers, ModeRegistry


def _request(response_model, kwargs):
    return response_model, kwargs


def _reask(kwargs, response, exception):
    del response, exception
    return kwargs


def _response(response, response_model, validation_context=None, strict=None, stream=False, is_async=False):
    del stream, is_async
    return response_model.model_validate(response, context=validation_context, strict=strict)


def _handlers() -> ModeHandlers:
    return ModeHandlers(_request, _reask, _response)


def test_invalid_names_and_operands():
    hooks, invalid = Hooks(), cast(Any, "completion:missing")
    with pytest.raises(ValueError, match="Invalid hook name: completion:missing"):
        hooks.get_hook_name(invalid)
    assert hooks.__add__(invalid) is hooks.__iadd__(invalid) is NotImplemented
    with pytest.raises(TypeError, match="Expected Hooks instance"):
        Hooks.combine(hooks, invalid)


@given(st.lists(st.sampled_from(("remove", "add", "keep")), max_size=20))
def test_mutation_affects_only_the_next_emission(actions):
    hooks, seen = Hooks(), []

    def register(index, action):
        def handler(first):
            seen.append(index)
            if first and action == "remove":
                hooks.off("completion:response", handler)
            if first and action == "add":
                hooks.on("completion:response", lambda _: seen.append(-index - 1))

        hooks.on(HookName.COMPLETION_RESPONSE, handler)

    for i, action in enumerate(actions):
        register(i, action)
    hooks.emit_completion_response(True)
    assert seen == list(range(len(actions)))
    seen.clear()
    hooks.emit_completion_response(False)
    retained = [i for i, action in enumerate(actions) if action != "remove"]
    added = [-i - 1 for i, action in enumerate(actions) if action == "add"]
    assert seen == retained + added
    assert bool(hooks._handlers) == bool(seen)


@given(st.lists(st.integers(0, 4)), st.lists(st.integers(0, 4)), st.integers(0, 4))
def test_combining_and_copying_preserves_order_and_duplicate_callbacks(left, right, remove):
    """7ce209d9. Combining request hooks does not alter either source."""
    seen = []

    def callback(n):
        return lambda **kwargs: seen.append((n, kwargs))

    callbacks = [callback(n) for n in range(5)]
    a, b = Hooks(), Hooks()
    for hooks, values in ((a, left), (b, right)):
        for value in values:
            hooks.on("completion:kwargs", callbacks[value])
    combined = a + b
    copied = combined.copy()
    original = a
    a += b
    assert a is original
    combined.off("completion:kwargs", callbacks[remove])
    kept = left + right
    if remove in kept:
        kept.remove(remove)
    b.clear("completion:kwargs")
    for hooks, expected in ((combined, kept), (copied, left + right), (a, left + right), (b, [])):
        seen.clear()
        hooks.emit_completion_arguments(model="local")
        assert seen == [(n, {"model": "local"}) for n in expected]
        hooks.clear()
        assert not hooks._handlers


@pytest.mark.parametrize("event", [HookName.COMPLETION_ERROR, HookName.COMPLETION_LAST_ATTEMPT, HookName.PARSE_ERROR])
def test_error_dispatch_survives_opaque_and_failing_handlers(event):
    seen, error, hooks = [], ValueError("invalid"), Hooks()

    class Opaque:
        __signature__ = object()

        def __call__(self, error):
            seen.append(error)

    def broken(value):
        seen.append(value)
        raise TypeError("private detail")

    for listener in (Opaque(), broken, lambda value, **kwargs: seen.append((value, kwargs))):
        hooks.on(event, listener)
    with pytest.warns(UserWarning, match=f"Error in {event.value} handler") as caught:
        getattr(hooks, "emit_" + event.name.lower())(error, attempt_number=3)
    assert seen == [error, error, (error, {"attempt_number": 3})]
    assert len(caught) == 1 and "TypeError" in str(caught[0].message)
    assert "private detail" not in str(caught[0].message)


@given(st.dictionaries(st.sampled_from(["error", "other", "attempt_number"]), st.integers()))
def test_callbacks_follow_python_argument_binding(metadata):
    seen, hooks = [], Hooks()

    def named(error, **kw):
        seen.append((error, kw))

    def positional(error, /, **kw):
        seen.append((error, kw))

    class Callback:
        def method(self, error, *, attempt_number=None):
            seen.append((error, attempt_number))

    method = Callback().method

    @wraps(method)
    def wrapped(*args, **kw):
        method(*args, **kw)

    @wraps(named)
    def variadic(*args, **kw):
        named(*args, **kw)

    @wraps(positional)
    def mutating(*_args, **kw):
        kw.clear()

    for callback in (mutating, named, variadic, positional, method, wrapped):
        hooks.on(HookName.PARSE_ERROR, callback)
    exc = ValueError()
    hooks.emit(HookName.PARSE_ERROR, exc, **metadata)
    extra = {k: v for k, v in metadata.items() if k != "error"}
    assert seen == [
        (exc, extra),
        (exc, extra),
        (exc, metadata),
        (exc, metadata.get("attempt_number")),
        (exc, metadata.get("attempt_number")),
    ]


KEYS = st.tuples(
    st.sampled_from([Provider.OPENAI, Provider.ANTHROPIC, Provider.COHERE]), st.sampled_from([Mode.JSON, Mode.TOOLS])
)


@given(st.lists(st.tuples(KEYS, st.sampled_from(("lazy", "publish", "read"))), max_size=30))
def test_registry_transitions_and_queries(operations):
    """96984048. A mode stays discoverable before, during and after import."""
    registry, known, pending, loaded = ModeRegistry(), set(), set(), []

    def load(key):
        assert registry.is_registered(*key) and key in registry.list_modes()
        loaded.append(key)
        return _handlers()

    for key, op in operations:
        provider, mode = key
        loaded.clear()
        if op == "lazy" and key in known:
            with pytest.raises(ConfigurationError, match="already registered"):
                registry.register_lazy(*key, _handlers)
        elif op == "lazy":
            registry.register_lazy(*key, lambda key=key: load(key))
            known.add(key)
            pending.add(key)
        elif op == "publish":
            registry.register(provider, mode, _request, _reask, _response)
            known.add(key)
            pending.discard(key)
        elif key in known:
            assert registry.get_handlers(*key) is registry.get_handlers(*key)
            assert registry.get_handler(*key) is _request
        else:
            with pytest.raises(KeyError, match="not registered"):
                registry.get_handlers(*key)
        ordered = sorted(known, key=lambda k: (k[0].value, k[1].value))
        assert registry.list_modes() == ordered
        assert registry.get_providers_for_mode(mode) == [p for p, m in ordered if m == mode]
        assert registry.get_modes_for_provider(provider) == [m for p, m in ordered if p == provider]
        assert loaded == ([key] if op == "read" and key in pending else [])
        pending.difference_update(loaded)


def test_registry_distinguishes_unknown_and_absent_callbacks():
    registry, key = ModeRegistry(), (Provider.OPENAI, Mode.JSON)
    registry.register_lazy(*key, _handlers)
    with pytest.raises(KeyError, match="No stream_extractor registered"):
        registry.get_handler(*key, "stream")
    with pytest.raises(ValueError, match="Invalid handler_type: unknown"):
        registry.get_handler(*key, "unknown")


def test_registry_normalizes_legacy_mode_before_handler_lookup() -> None:
    registry = ModeRegistry()
    registry.register(Provider.ANTHROPIC, Mode.TOOLS, _request, _reask, _response)

    reset_deprecated_mode_warnings()
    with pytest.warns(DeprecationWarning, match="Mode.ANTHROPIC_TOOLS is deprecated"):
        handlers = registry.get_handlers(Provider.ANTHROPIC, Mode.ANTHROPIC_TOOLS)

    assert handlers.request_handler is _request
    assert registry.is_registered(Provider.ANTHROPIC, Mode.ANTHROPIC_TOOLS)
    reset_deprecated_mode_warnings()


def test_registry_finds_bound_handler_class_and_handles_unbound_or_missing_modes() -> None:
    registry = ModeRegistry()

    class Handler:
        def request(self, response_model: Any, kwargs: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
            return response_model, kwargs

    assert registry.get_handler_class(Provider.OPENAI, Mode.JSON) is None

    handler = Handler()
    registry.register(Provider.OPENAI, Mode.JSON, handler.request, _reask, _response)
    registry.register(Provider.ANTHROPIC, Mode.JSON, _request, _reask, _response)

    assert registry.get_handler_class(Provider.OPENAI, Mode.JSON) is Handler
    assert registry.get_handler_class(Provider.ANTHROPIC, Mode.JSON) is None


@given(st.permutations([Mode.TOOLS, Mode.JSON, Mode.JSON_SCHEMA, Mode.PARALLEL_TOOLS]))
def test_default_modes_never_override_eager_or_lazy_extensions(modes):
    eager, lazy, load, other = modes
    registry = ModeRegistry()
    provider = Provider.OPENAI
    registry.register(provider, eager, _request, _reask, _response)
    registry.register_lazy(provider, lazy, _handlers)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(registry_module, "mode_registry", registry)
        registry_module._register_default_lazy_handlers()
        assert registry.get_handlers(provider, load).request_handler is not _request
        assert set(registry._handlers) == {(provider, eager), (provider, load)}
        assert registry._lazy_loaders[provider, lazy] is _handlers
        assert (provider, other) in registry._lazy_loaders
        assert registry.get_handler(provider, eager) is _request
        assert registry.get_handlers(provider, lazy).request_handler is _request


def test_extension_can_register_during_import(monkeypatch):
    registry = ModeRegistry()
    monkeypatch.setattr(registry_module, "mode_registry", registry)
    key = Provider.OPENAI, Mode.JSON
    name = "instructor.v2.providers.example.handlers"

    def load(module, **_):
        assert module == name
        registry.register(*key, _request, _reask, _response)

    monkeypatch.setattr(registry_module, "__import__", load, raising=False)
    assert registry_module._lazy_handler_loader(name, *key).request_handler is _request


def test_unknown_provider_url_does_not_guess_a_provider() -> None:
    assert get_provider("https://api.example.invalid/v1") is Provider.UNKNOWN


def test_provider_helpers_detect_known_urls_and_normalize_legacy_modes() -> None:
    assert get_provider("https://api.openai.com/v1") is Provider.OPENAI
    assert provider_from_mode(Mode.ANTHROPIC_TOOLS) is Provider.ANTHROPIC
    assert provider_from_mode(Mode.JSON, Provider.COHERE) is Provider.COHERE
    reset_deprecated_mode_warnings()
    with pytest.warns(DeprecationWarning, match="Mode.ANTHROPIC_TOOLS is deprecated"):
        normalized = normalize_mode_for_provider(Mode.ANTHROPIC_TOOLS, Provider.ANTHROPIC)
    assert normalized is Mode.TOOLS
    assert normalize_mode_for_provider(Mode.JSON, Provider.COHERE) is Mode.JSON
    reset_deprecated_mode_warnings()


@given(st.uuids())
def test_hook_warning_hides_caller_source_and_chained_runtime_values(key):
    """2a8db246. Even warnings-as-errors must exclude a provider's private payload."""
    hooks = Hooks()

    def fail(error: Exception) -> None:
        raise LookupError("private hook detail") from error

    hooks.on("completion:error", fail)
    with pytest.warns(UserWarning) as caught:
        hooks.emit(HookName.COMPLETION_ERROR, RuntimeError("private inline detail"))
    warning = caught[0]
    formatted = warnings.formatwarning(warning.message, warning.category, warning.filename, warning.lineno)
    assert "private inline detail" not in formatted

    runtime_value = f"private-{key}"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning) as raised:
            hooks.emit_completion_error(RuntimeError(runtime_value))
    trace = "".join(traceback.format_exception(type(raised.value), raised.value, raised.value.__traceback__))
    assert runtime_value not in trace
    assert "private hook detail" not in trace


@given(st.integers(), st.booleans())
def test_hook_receives_requested_metadata_exactly_once(number: int, last: bool):
    """191bf2ad, 9eebba28. Adding metadata must preserve callbacks that request a subset."""
    calls = []
    hooks = Hooks()
    hooks.emit_completion_response("unused")
    assert not hooks._handlers

    def callback(exc: Exception, /, *, attempt_number: int):
        calls.append((exc, attempt_number))

    hooks.on(HookName.COMPLETION_ERROR, callback)
    exc = ValueError("invalid")
    hooks.emit_completion_error(exc, attempt_number=number, is_last_attempt=last)
    assert calls == [(exc, number)]


@given(detect=st.booleans(), messages=st.lists(st.text()))
def test_request_handlers_own_their_option_dictionary(detect, messages):
    handlers = _handlers()

    def convert(messages, autodetect_images=False):
        for turn in messages:
            turn["content"][0]["text"] += "!"
        return messages[::-1] if autodetect_images else []

    handlers.message_converter = convert
    turns = [{"content": [{"text": text}]} for text in messages]
    options = {"messages": turns, "autodetect_images": detect}
    _, outgoing = handlers.prepare(None, options, parallel=False)
    assert outgoing == {
        "messages": [{"content": [{"text": text + "!"}]} for text in reversed(messages)] if detect else []
    }
    assert [turn["content"][0]["text"] for turn in turns] == messages
    assert options == {"messages": turns, "autodetect_images": detect}
