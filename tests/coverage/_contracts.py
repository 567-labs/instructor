"""Factory diagnostics shared across native SDK wrappers."""

from collections.abc import Callable

import pytest

from instructor import Mode, Provider
from instructor.v2.core.errors import ClientError, ModeError


def assert_factory_errors(
    factory: Callable[..., object], client: object, provider: Provider, unsupported: Mode, *supported: Mode
) -> str:
    with pytest.raises(ModeError, match=f"Invalid mode '{unsupported.value}' for provider '{provider.value}'") as error:
        factory(client, mode=unsupported)
    assert error.value.provider == provider.value and error.value.mode == unsupported.value
    for mode in (Mode.TOOLS, *supported):
        assert mode.value in error.value.valid_modes and mode.value in str(error.value)
    with pytest.raises(ClientError, match="Client must be an instance.*Got: object") as invalid:
        factory(object())
    return str(invalid.value)
