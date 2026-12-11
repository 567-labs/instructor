"""Every alias resolves only for its provider and warns once on first use."""

import warnings

import pytest

from instructor import Mode, Provider
from instructor.v2.core import mode_registry, normalize_mode
from instructor.v2.core.mode import DEPRECATED_TO_CORE, reset_deprecated_mode_warnings
from instructor.v2.core.providers import provider_from_mode

GENERIC = {
    Mode.TOOLS,
    Mode.JSON,
    Mode.JSON_SCHEMA,
    Mode.MD_JSON,
    Mode.PARALLEL_TOOLS,
    Mode.RESPONSES_TOOLS,
    Mode.DECISIONS,
}
GATEWAY = {Mode.FUNCTIONS, Mode.TOOLS_STRICT, Mode.JSON_O1, Mode.RESPONSES_TOOLS_WITH_INBUILT_TOOLS}


@pytest.mark.parametrize("mode", Mode)
def test_route_and_deprecation(mode: Mode, monkeypatch):
    monkeypatch.setattr("instructor.v2.core.mode._deprecated_modes_warned", set())
    prefix = mode.name.partition("_")[0]
    owner = Provider.AZURE_OPENAI if prefix == "AZURE" else Provider.__members__.get(prefix)
    assert (owner is None) == (mode in GENERIC | GATEWAY)
    for provider in Provider:
        assert provider_from_mode(mode, provider) is (owner or provider)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        if mode in GENERIC:
            Mode.warn_deprecated_mode(mode)
            assert mode not in DEPRECATED_TO_CORE
            assert all(normalize_mode(p, mode) is mode for p in Provider)
            assert not seen
            return
        if owner:
            for foreign in set(Provider) - {owner, Provider.GENERATIVE_AI if owner is Provider.GENAI else owner}:
                assert normalize_mode(foreign, mode) is mode
                assert not mode_registry.is_registered(foreign, mode)
            assert not seen
        provider = owner or Provider.OPENAI
        canonical = normalize_mode(provider, mode)
        assert canonical is DEPRECATED_TO_CORE[mode] and canonical in GENERIC
        assert mode_registry.is_registered(provider, mode)
        assert [w.category for w in seen] == [DeprecationWarning]
        assert f"Use Mode.{canonical.name}" in str(seen[0].message)
        assert f"Mode.{mode.name} is deprecated" in str(seen[0].message)
        reset_deprecated_mode_warnings()
        assert normalize_mode(provider, mode) is canonical
        assert len(seen) == 2 and str(seen[0].message) == str(seen[1].message)
