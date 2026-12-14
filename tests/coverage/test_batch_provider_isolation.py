"""An unavailable SDK must disable exactly its own batch factory."""

import importlib.util
import runpy
from itertools import combinations
from types import SimpleNamespace

import pytest

import instructor.batch.providers as registry

pytestmark = pytest.mark.unit
names = {"openai": "OpenAI", "mistralai": "Mistral", "anthropic": "Anthropic"}


@pytest.mark.parametrize("target", [registry, importlib.util], ids=["imported", "standalone"])
@pytest.mark.parametrize("sdk,name", names.items())
@pytest.mark.parametrize("missing", [set(group) for n in range(len(names) + 1) for group in combinations(names, n)])
def test_disable_only_missing_sdks(monkeypatch, target, sdk, name, missing: set[str]) -> None:
    """ee7e1260. Check every subset in standalone and imported namespaces."""
    real = importlib.util.find_spec
    monkeypatch.setattr(target, "find_spec", lambda package: None if package in missing else real(package))
    module = registry
    if target is importlib.util:
        module = SimpleNamespace(**runpy.run_path(registry.__file__, run_name=registry.__name__ + ".isolated"))
    attribute = name + "Provider"
    assert attribute in module.__all__
    cls = getattr(module, attribute)
    if sdk in missing:
        assert cls is None
        with pytest.raises(ValueError, match=f"{name} is not installed"):
            module.get_provider(name.lower())
        return
    assert issubclass(cls, registry.BatchProvider)
    assert isinstance(module.get_provider(name.lower()), cls)


@pytest.mark.parametrize("name", names.values())
def test_explicit_module_override_disables_provider(monkeypatch, name):
    monkeypatch.setitem(vars(registry), name + "Provider", None)
    with pytest.raises(ValueError, match=f"{name} is not installed"):
        registry.get_provider(name.lower())


@pytest.mark.parametrize("name", ["unknown", "gemini"])
def test_unsupported_provider_name_raises(name):
    with pytest.raises(ValueError, match=f"Unsupported provider: {name}"):
        registry.get_provider(name)
    with pytest.raises(AttributeError):
        getattr(registry, name + "Provider")
