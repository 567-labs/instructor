"""Public install boundaries, including absence and broken transitive imports."""

import subprocess
import sys
from importlib import import_module
from importlib.util import find_spec
from runpy import run_path
from typing import get_type_hints
from unittest.mock import Mock, patch

import pytest
from hypothesis import example, given, strategies as st
from tenacity import AsyncRetrying, Retrying

import instructor
from instructor._optional import _available, require, sdk_attribute
from instructor.v2.core import media_http, remote
from instructor.v2.core.client import AsyncResponse, Response
from instructor.v2.core.patch import AsyncInstructorChatCompletionCreate, InstructorChatCompletionCreate
from instructor.v2.core.provider_specs import FACTORIES, PROVIDER_SPECS
from instructor.v2.core.retry import _initialize_usage, retry_async_v2, retry_sync_v2
from instructor.v2.providers import anthropic, genai, openai
from instructor.v2.providers.openai.schema import make_strict_schema


def test_optional_sdk_exports(monkeypatch):
    specs = [s for s in PROVIDER_SPECS.values() if s.handler_module]
    assert all(find_spec(module) for module in {s.handler_module for s in specs} if module)
    assert {s.from_function or PROVIDER_SPECS[s.canonical_provider].from_function for s in specs} <= FACTORIES.keys()
    for name, spec in FACTORIES.items():
        assert spec.client_module
        factory = getattr(import_module(spec.client_module), name)
        assert callable(factory)
        assert getattr(instructor, name) is getattr(instructor.v2, name) is factory
    for package in (openai, anthropic, genai):
        name = "from_" + package.__name__.rsplit(".", 1)[-1]
        assert getattr(package, name) is getattr(instructor, name)
    monkeypatch.delattr(instructor, "__all__", raising=False)
    assert "from_openai" in instructor.__all__
    assert not hasattr(instructor, "from_unknown")
    monkeypatch.delitem(sys.modules, "openai", raising=False)
    assert _initialize_usage(instructor.Provider.GENAI) is None


@pytest.mark.parametrize("name", [None, "backend"])
def test_install_hint_does_not_mask_a_broken_dependency(monkeypatch, name):
    with pytest.raises(ImportError, match="Client unavailable"):
        sdk_attribute("collections:MissingClient", required="Client unavailable")
    monkeypatch.setitem(sys.modules, "requests", None)
    with pytest.raises(ImportError, match=r"instructor\[media\]"):
        media_http.probe_remote_content_type("https://example.org")

    failure = ModuleNotFoundError(name=name)
    monkeypatch.setattr("instructor._optional.import_module", Mock(side_effect=failure))
    with pytest.raises(ModuleNotFoundError) as info:
        require("requests", "media")
    assert info.value is failure
    assert info.value.name == name


def test_lazy_media_uses_the_protected_transport():
    with patch.object(remote, "probe_remote_content_type") as fetch:
        assert media_http.probe_remote_content_type("https://example.org", timeout=9) is fetch.return_value
        fetch.assert_called_once_with("https://example.org", timeout=9)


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
    from typing_extensions import get_overloads

    from instructor import _factory

    with monkeypatch.context() as older:
        older.setattr(sys, "version_info", (3, 10, 0))
        backport = run_path(_factory.__file__)["from_provider"]
    assert get_overloads(backport)
    for old, new in zip(get_overloads(backport), get_overloads(_factory.from_provider), strict=True):
        assert old.__annotations__ == new.__annotations__
        assert get_type_hints(old)["return"] == get_type_hints(new)["return"]


@pytest.mark.parametrize("name", ["openai", "anthropic", "bedrock", "cohere", "genai", "mistral", "xai"])
def test_native_factories_resolve_public_annotations(name: str):
    factory = getattr(instructor.v2, f"from_{name}")
    hints = get_type_hints(factory)
    assert "client" in hints
    assert {instructor.Instructor, instructor.AsyncInstructor} <= set(hints["return"].__args__)
    if name in ("openai", "anthropic"):
        assert getattr(instructor, factory.__name__) is factory
        assert len(hints["client"].__args__) >= 2


@pytest.mark.parametrize(
    "provider,binding,target",
    [
        ("anthropic.client", "anthropic", "anthropic"),
        ("xai.client", "SyncClient", "xai_sdk.sync.client"),
        ("fireworks.client", "Fireworks", "fireworks"),
        ("mistral.client", "Mistral", "mistralai.client"),
        ("openrouter", "from_openrouter", ".client"),
        ("openrouter", "OpenRouterJSONSchemaHandler", ".handlers"),
    ],
)
def test_missing_sdk_transport_is_not_a_missing_provider(monkeypatch, provider, binding, target):
    import builtins
    import importlib

    module = import_module("instructor.v2.providers." + provider)
    owner, attribute = (
        (importlib, "import_module") if provider in ("mistral.client", "openrouter") else (builtins, "__import__")
    )
    original = getattr(owner, attribute)
    missing = ModuleNotFoundError("missing dependency", name="transport.client")

    def broken(module, *args, **kwargs):
        if module == target:
            raise missing
        return original(module, *args, **kwargs)

    monkeypatch.setattr(owner, attribute, broken)
    with pytest.raises(ModuleNotFoundError) as caught:
        module.__getattr__(binding)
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
    assert set(exports) & {"from_anthropic", "from_openai"} == {"from_anthropic"}
    assert len(calls) == len(set(calls))
    assert set(calls) == {spec.sdk_module for spec in FACTORIES.values()}


@pytest.mark.parametrize(
    "policy,client,facade,callback,retry",
    [
        (Retrying, instructor.Instructor, Response, InstructorChatCompletionCreate, retry_sync_v2),
        (AsyncRetrying, instructor.AsyncInstructor, AsyncResponse, AsyncInstructorChatCompletionCreate, retry_async_v2),
    ],
)
@given(method=st.sampled_from(["create", "create_with_completion", "create_iterable", "create_partial"]))
def test_retry_annotations_are_resolvable_without_a_provider(method, policy, client, facade, callback, retry):
    """Every client operation accepts the matching Tenacity policy (4327e14a)."""
    from instructor.v2.core import retry as module

    assert not hasattr(module, "unknown_policy")
    assert getattr(module, policy.__name__) is policy
    for call in (getattr(client, method), getattr(facade, method), callback.__call__, retry):
        assert get_type_hints(call)["max_retries"] == int | policy


@pytest.mark.parametrize(
    ("provider", "bindings", "message"),
    [
        ("anthropic", ("anthropic",), "anthropic is not installed"),
        ("bedrock", ("BaseClient",), "botocore"),
        ("cerebras", ("Cerebras", "AsyncCerebras"), "cerebras-cloud-sdk"),
        ("cohere", ("cohere",), "cohere"),
        ("fireworks", ("Fireworks", "AsyncFireworks"), "fireworks-ai"),
        ("genai", ("Client",), "google-genai is not installed"),
        ("groq", ("groq",), "groq"),
        ("mistral", ("Mistral",), "mistralai"),
        ("writer", ("Writer", "AsyncWriter"), "writer-sdk"),
        ("xai", ("SyncClient", "AsyncClient", "xchat"), "xai-sdk"),
    ],
)
def test_client_namespace_without_its_sdk(monkeypatch, provider, bindings, message):
    from instructor.v2.core.errors import ClientError, ConfigurationError

    factory = f"from_{provider}"
    spec = FACTORIES[factory]
    assert spec.client_module
    assert spec.sdk_module
    client = import_module(spec.client_module)
    original = {key: getattr(client, key) for key in bindings}
    modules = [name for name in sys.modules if name.startswith(spec.sdk_module + ".")]
    with monkeypatch.context() as ctx:
        for module in (*modules, spec.sdk_module):
            ctx.setitem(sys.modules, module, None)
        assert all(getattr(client, name) is None for name in bindings)
        for binding in bindings:
            ctx.setitem(vars(client), binding, None)
        with pytest.raises(ClientError, match=message) as error:
            getattr(client, factory)(object())
        assert f"instructor[{spec.extra}]" in str(error.value)
        match provider:
            case "xai":
                for asynchronous in (False, True):
                    with pytest.raises(ConfigurationError, match=r"uv pip install .*instructor\[xai\]"):
                        instructor.from_provider("xai/local", api_key="local", async_client=asynchronous)
                from instructor.v2.providers.xai import handlers

                with pytest.raises(ImportError, match="xai_sdk is required"):
                    handlers._convert_messages([{"role": "user", "content": "hello"}])
            case "genai":
                from instructor.v2.providers.genai import multimodal

                with pytest.raises(ImportError, match="google-genai package is required"):
                    multimodal._types()
    assert all(getattr(client, key) is value for key, value in original.items())


@given(child=st.from_regex("[a-z]{4,12}", fullmatch=True))
@example(child="generativeai")
@example(child="genai")
def test_missing_namespace_is_optional_but_a_broken_dependency_is_visible(child):
    """ddeea0ad, f1ba6885, edeb055e. Looking up a dotted SDK must survive an absent google namespace."""
    name = f"google.{child}"
    with pytest.MonkeyPatch.context() as patch:
        patch.delitem(sys.modules, name, raising=False)
        patch.setitem(sys.modules, "google", None)
        assert not _available("google")
        assert not _available(name)

        patch.setattr("importlib.util.find_spec", Mock(side_effect=ModuleNotFoundError(name="sdk_transport")))
        with pytest.raises(ModuleNotFoundError) as error:
            _available(name)
        assert error.value.name == "sdk_transport"


def test_every_factory_reports_missing_sdks_in_a_fresh_interpreter():
    modules = {spec.sdk_module.partition(".")[0] for spec in FACTORIES.values() if spec.sdk_module}
    script = f"""
import sys
sys.modules.update(dict.fromkeys({sorted(modules | {"boto3"})}))
from tests.packaging.contract import missing_providers
missing_providers()
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=30)
