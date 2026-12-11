"""Public install boundaries, including absence and broken transitive imports."""

import sys
from typing import Any, get_type_hints

import pytest
from hypothesis import example, given, strategies as st

import instructor
from instructor._optional import _available, require, sdk_attribute
from instructor.v2.core import media_http, remote
from instructor.v2.core.client import AsyncResponse, Response
from instructor.v2.core.patch import AsyncInstructorChatCompletionCreate, InstructorChatCompletionCreate
from instructor.v2.core.provider_specs import FACTORIES
from instructor.v2.core.retry import _initialize_usage, retry_async_v2, retry_sync_v2
from instructor.v2.providers import anthropic, openai
from instructor.v2.providers.openai.schema import make_strict_schema


def test_optional_sdk_exports(monkeypatch):
    assert openai.from_openai is instructor.from_openai
    assert anthropic.from_anthropic is instructor.from_anthropic
    monkeypatch.delattr(instructor, "__all__", raising=False)
    assert "from_openai" in instructor.__all__
    assert not hasattr(instructor, "from_unknown")
    monkeypatch.delitem(sys.modules, "openai", raising=False)
    assert _initialize_usage(instructor.Provider.GENAI) is None


def test_install_hint_does_not_mask_a_broken_dependency(monkeypatch):
    with pytest.raises(ImportError, match="Client unavailable"):
        sdk_attribute("collections:MissingClient", required="Client unavailable")
    monkeypatch.setitem(sys.modules, "requests", None)
    with pytest.raises(ImportError, match=r"instructor\[media\]"):
        media_http.probe_remote_content_type("https://example.org")

    def broken(name: str) -> Any:
        raise ModuleNotFoundError(name, name="backend")

    monkeypatch.setattr("instructor._optional.import_module", broken)
    with pytest.raises(ModuleNotFoundError) as info:
        require("requests", "media")
    assert info.value.name == "backend"


def test_lazy_media_uses_the_protected_transport(monkeypatch):
    seen = []
    monkeypatch.setattr(remote, "probe_remote_content_type", lambda url, **kw: seen.append((url, kw)))
    media_http.probe_remote_content_type("https://example.org", timeout=9)
    assert seen == [("https://example.org", {"timeout": 9})]


def test_strict_schema_resolves_escaped_local_refs_only():
    name = {"type": "string"}
    schema = {"$defs": {"a/b~c": name}, "$ref": "#/$defs/a~1b~0c"}
    assert make_strict_schema(schema)["type"] == "string"
    with pytest.raises(ValueError, match="ref"):
        make_strict_schema({"$ref": "https://example.org", "title": "external"})


@pytest.mark.parametrize("flag", [True, False])
def test_boolean_schema_reference_retains_siblings(flag: bool) -> None:
    schema = {"$defs": {"flag": flag}, "$ref": "#/$defs/flag", "description": "guard"}
    assert make_strict_schema(flag) is flag
    assert make_strict_schema(schema) == schema


def test_factory_typing_backport_preserves_the_overloads(monkeypatch):
    from runpy import run_path

    from typing_extensions import get_overloads

    from instructor import _factory

    with monkeypatch.context() as older:
        older.setattr(sys, "version_info", (3, 10, 0))
        backport = run_path(_factory.__file__)["from_provider"]
    assert len(get_overloads(backport)) == 4
    for old, new in zip(get_overloads(backport), get_overloads(_factory.from_provider), strict=True):
        assert old.__annotations__ == new.__annotations__
        assert get_type_hints(old)["return"] is get_type_hints(new)["return"]


@pytest.mark.parametrize("name", ["openai", "anthropic", "bedrock", "cohere", "genai", "mistral", "xai"])
def test_native_factories_resolve_public_annotations(name: str):
    factory = getattr(instructor.v2, f"from_{name}")
    hints = get_type_hints(factory)
    assert "client" in hints
    assert {instructor.Instructor, instructor.AsyncInstructor} <= set(hints["return"].__args__)
    if name in ("openai", "anthropic"):
        assert getattr(instructor, factory.__name__) is factory
        assert len(hints["client"].__args__) >= 2


async def test_fireworks_legacy_layout_and_stream_defaults(monkeypatch):
    from types import SimpleNamespace

    from instructor.v2.providers.fireworks import client

    class Async:
        chat = SimpleNamespace(completions=SimpleNamespace(acreate=lambda **kw: kw))

    monkeypatch.setitem(sys.modules, "fireworks", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fireworks.client", SimpleNamespace(Fireworks=object, AsyncFireworks=Async))
    assert client._sdk() == (object, Async, "acreate")
    monkeypatch.setitem(vars(client), "AsyncFireworks", Async)
    send = client._create(Async())
    assert await send() == {"stream": False}
    assert await send(stream=True) == {"stream": True}


@pytest.mark.parametrize("name", ["anthropic", "xai", "fireworks", "mistral", "client", "handlers"])
def test_missing_sdk_transport_is_not_a_missing_provider(monkeypatch, name):
    import builtins
    import importlib

    from instructor.v2.providers import _mistral_sdk, openrouter
    from instructor.v2.providers.anthropic import client as claude
    from instructor.v2.providers.fireworks import client as fireworks
    from instructor.v2.providers.xai import client as xai

    target, resolve = {
        "anthropic": ("anthropic", lambda: claude.__getattr__("anthropic")),
        "handlers": ("handlers", lambda: openrouter.__getattr__("OpenRouterJSONSchemaHandler")),
        "mistral": ("mistralai.client", _mistral_sdk.load_mistral_client_type),
        "xai": ("xai_sdk.sync.client", xai._sdk),
        "fireworks": ("fireworks", fireworks._sdk),
        "client": ("client", lambda: openrouter.__getattr__("from_openrouter")),
    }[name]
    owner, attribute = (importlib, "import_module") if name == "mistral" else (builtins, "__import__")
    original = getattr(owner, attribute)
    missing = ModuleNotFoundError("missing dependency", name="transport.client")

    def broken(module, *args, **kwargs):
        if module == target:
            raise missing
        return original(module, *args, **kwargs)

    monkeypatch.setattr(owner, attribute, broken)
    with pytest.raises(ModuleNotFoundError) as caught:
        resolve()
    assert caught.value is missing


def test_exports_probe_only_the_required_sdk_and_each_sdk_once(monkeypatch):
    calls = []

    def available(module):
        calls.append(module)
        return module == "anthropic"

    monkeypatch.delattr(instructor, "from_anthropic")
    monkeypatch.delattr(instructor, "__all__")
    monkeypatch.setattr("instructor._optional._available", available)
    assert instructor.from_anthropic is anthropic.from_anthropic
    assert calls == ["anthropic"]
    calls.clear()
    exports = instructor.__all__
    assert "from_anthropic" in exports and "from_openai" not in exports
    assert len(calls) == len(set(calls))
    assert set(calls) == {spec.sdk_module for spec in FACTORIES.values()}


@given(method=st.sampled_from(["create", "create_with_completion", "create_iterable", "create_partial"]))
def test_retry_annotations_are_resolvable_without_a_provider(method):
    """Every client operation accepts the matching Tenacity policy (4327e14a)."""

    from tenacity import AsyncRetrying, Retrying

    from instructor.v2.core import retry as module

    assert not hasattr(module, "unknown_policy")
    for policy, client, callback, retry in (
        (Retrying, instructor.Instructor, InstructorChatCompletionCreate, retry_sync_v2),
        (AsyncRetrying, instructor.AsyncInstructor, AsyncInstructorChatCompletionCreate, retry_async_v2),
    ):
        assert getattr(module, policy.__name__) is policy
        facade = Response if policy is Retrying else AsyncResponse
        for call in (getattr(client, method), getattr(facade, method), callback.__call__, retry):
            assert get_type_hints(call)["max_retries"] == int | policy


@pytest.mark.parametrize(
    ("provider", "bindings", "package"),
    [
        ("anthropic", ("anthropic",), "anthropic"),
        ("bedrock", ("BaseClient",), "botocore"),
        ("cerebras", ("Cerebras", "AsyncCerebras"), "cerebras-cloud-sdk"),
        ("cohere", ("cohere",), "cohere"),
        ("fireworks", ("Fireworks", "AsyncFireworks"), "fireworks-ai"),
        ("genai", ("Client",), "google-genai"),
        ("groq", ("groq",), "groq"),
        ("mistral", ("Mistral",), "mistralai"),
        ("writer", ("Writer", "AsyncWriter"), "writer-sdk"),
        ("xai", ("SyncClient", "AsyncClient", "xchat"), "xai-sdk"),
    ],
)
def test_client_namespace_without_its_sdk(monkeypatch, provider, bindings, package):
    import runpy
    from importlib import import_module

    from instructor.v2.core.errors import ClientError

    factory = f"from_{provider}"
    spec = FACTORIES[factory]
    assert spec.client_module and spec.sdk_module
    source = import_module(spec.client_module).__file__
    assert source
    for module in (spec.sdk_module, *tuple(sys.modules)):
        if module == spec.sdk_module or module.startswith(spec.sdk_module + "."):
            monkeypatch.setitem(sys.modules, module, None)
    client = runpy.run_path(source)
    assert all(client[name] is None for name in bindings)
    with pytest.raises(ClientError, match=package):
        client[factory](object())
    if provider == "xai":
        with pytest.raises(ImportError, match="xai_sdk is required"):
            client["_convert_messages"]([{"role": "user", "content": "hello"}])


def test_lazy_packages_report_only_a_missing_adapter_as_unavailable(monkeypatch):
    import runpy
    from importlib import import_module

    from instructor.v2.core.provider_specs import FACTORIES

    names = sorted({spec.client_module for spec in FACTORIES.values() if spec.client_module})
    for name in names:
        package = import_module(name.removesuffix(".client"))
        if not hasattr(package, "_LAZY_ATTRS"):
            continue
        factory = f"from_{name.split('.')[-2]}"
        with monkeypatch.context() as ctx:
            ctx.setitem(sys.modules, name, None)
            assert package.__file__
            isolated = runpy.run_path(package.__file__)
            assert isolated[factory] is None
            assert isolated["__all__"] == package.__all__


@given(child=st.from_regex("[a-z]{4,12}", fullmatch=True))
@example(child="generativeai")
@example(child="genai")
def test_missing_namespace_is_optional_but_a_broken_dependency_is_visible(child):
    """ddeea0ad, f1ba6885, edeb055e. Looking up a dotted SDK must survive an absent google namespace."""
    name = f"google.{child}"
    with pytest.MonkeyPatch.context() as patch:
        patch.delitem(sys.modules, name, raising=False)
        patch.setitem(sys.modules, "google", None)
        assert not _available(name)

        def broken(_):
            raise ModuleNotFoundError(name="sdk_transport")

        patch.setattr("importlib.util.find_spec", broken)
        with pytest.raises(ModuleNotFoundError) as error:
            _available(name)
        assert error.value.name == "sdk_transport"
