"""An unavailable SDK must disable exactly its own batch factory."""

import importlib.util
import runpy
from itertools import combinations

import pytest

import instructor.batch.providers as registry

pytestmark = pytest.mark.unit
names = {"openai": "OpenAI", "mistralai": "Mistral", "anthropic": "Anthropic"}


@pytest.mark.parametrize("standalone", [False, True])
@pytest.mark.parametrize("missing", [set(group) for n in range(len(names) + 1) for group in combinations(names, n)])
def test_disable_only_missing_sdks(monkeypatch, standalone: bool, missing: set[str]) -> None:
    """ee7e1260. Check every subset in standalone and imported namespaces."""
    real = importlib.util.find_spec
    target = importlib.util if standalone else registry
    monkeypatch.setattr(target, "find_spec", lambda name: None if name in missing else real(name))
    if standalone:
        lookup = runpy.run_path(registry.__file__, run_name=registry.__name__ + ".isolated").__getitem__
    else:
        lookup = lambda name: getattr(registry, name)
    for sdk, name in names.items():
        attribute = name + "Provider"
        assert attribute in lookup("__all__")
        cls = lookup(attribute)
        if sdk in missing:
            assert cls is None
            with pytest.raises(ValueError, match=f"{name} is not installed"):
                lookup("get_provider")(name.lower())
        else:
            assert issubclass(cls, registry.BatchProvider)
            assert isinstance(lookup("get_provider")(name.lower()), cls)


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
