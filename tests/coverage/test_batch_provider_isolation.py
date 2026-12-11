"""An unavailable SDK must disable exactly its own batch factory."""

import importlib
import importlib.util
import runpy
from itertools import combinations

import pytest

import instructor.batch.providers as registry

pytestmark = pytest.mark.unit
names = {"openai": "OpenAI", "mistralai": "Mistral", "anthropic": "Anthropic"}


@pytest.mark.parametrize("standalone", [False, True])
@pytest.mark.parametrize("missing", [set(group) for n in range(len(names) + 1) for group in combinations(names, n)])
def test_disable_only_missing_sdks(standalone: bool, missing: set[str]) -> None:
    """ee7e1260. Check every subset in standalone and imported namespaces."""
    real = importlib.util.find_spec
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(importlib.util, "find_spec", lambda name: None if name in missing else real(name))
            if standalone:
                lookup = runpy.run_path(registry.__file__, run_name=registry.__name__ + ".isolated").__getitem__
            else:
                importlib.reload(registry)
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
    finally:
        importlib.reload(registry)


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


def test_abstract_provider_contract():
    expected = {
        "submit_batch",
        "get_status",
        "retrieve_results",
        "download_results",
        "cancel_batch",
        "delete_batch",
        "list_batches",
    }
    assert registry.BatchProvider.__abstractmethods__ == expected
    with pytest.raises(TypeError, match="abstract methods"):
        registry.BatchProvider()  # ty: ignore[call-non-callable]
