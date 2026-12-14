"""Every alias resolves only for its provider and warns once on first use."""

import warnings

import pytest

from instructor import Mode, Provider
from instructor.v2.core import mode_registry, normalize_mode
from instructor.v2.core.mode import DEPRECATED_TO_CORE, reset_deprecated_mode_warnings
from instructor.v2.core.providers import provider_from_mode

PREFIXES = {**Provider.__members__, "AZURE": Provider.AZURE_OPENAI}
GOOGLE = {Provider.GEMINI, Provider.VERTEXAI, Provider.GENAI, Provider.GENERATIVE_AI}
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
def test_route_and_deprecation(mode: Mode, monkeypatch, recwarn):
    monkeypatch.setattr("instructor.v2.core.mode._deprecated_modes_warned", set())
    prefix = mode.name.partition("_")[0]
    owner = PREFIXES.get(prefix)
    assert (owner is None) == (mode in GENERIC | GATEWAY)
    assert all(provider_from_mode(mode, p) is PREFIXES.get(prefix, p) for p in Provider)

    warnings.simplefilter("always")
    if mode in GENERIC:
        Mode.warn_deprecated_mode(mode)
        assert mode not in DEPRECATED_TO_CORE
        google_mode = {Mode.MD_JSON: Mode.JSON}.get(mode, mode)
        assert all(normalize_mode(p, mode) is google_mode for p in GOOGLE)
        assert all(normalize_mode(p, mode) is mode for p in set(Provider) - GOOGLE)
        assert not recwarn
        return

    # Google aliases share one backend. Unprefixed modes are portable.
    peers = {**dict.fromkeys(GOOGLE, GOOGLE), None: set(Provider)}
    foreign = set(Provider) - peers.get(owner, {owner})
    assert all(normalize_mode(p, mode) is mode for p in foreign)
    assert not any(mode_registry.is_registered(p, mode) for p in foreign)
    assert not recwarn
    provider = PREFIXES.get(prefix, Provider.OPENAI)
    canonical = normalize_mode(provider, mode)
    assert canonical is DEPRECATED_TO_CORE[mode]
    assert canonical in GENERIC
    assert mode_registry.is_registered(provider, mode)
    (warning,) = recwarn
    assert warning.category is DeprecationWarning
    assert warning.filename == __file__
    assert f"Use Mode.{canonical.name}" in str(warning.message)
    assert f"Mode.{mode.name} is deprecated" in str(warning.message)
    reset_deprecated_mode_warnings()
    assert normalize_mode(provider, mode) is canonical
    assert [str(w.message) for w in recwarn] == [str(warning.message)] * 2
