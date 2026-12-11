"""Shared provider capability matrix for v2 tests."""

from __future__ import annotations

from instructor import Mode, Provider
from instructor.v2.core.provider_specs import PROVIDER_SPECS
from instructor.v2.core.registry import mode_registry

TEST_PROVIDER_SPECS = {
    provider: spec
    for provider, spec in PROVIDER_SPECS.items()
    if spec.handler_module is not None and spec.from_function is not None
}


PROVIDER_HANDLER_MODES = {provider: spec.supported_modes for provider, spec in PROVIDER_SPECS.items()}


def registered_pairs() -> list[tuple[Provider, Mode]]:
    return mode_registry.list_modes()
