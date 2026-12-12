"""Assert the first use of a legacy mode warns with its actual replacement."""

from contextlib import contextmanager

import pytest

from instructor import Mode
from instructor.v2.core.mode import DEPRECATED_TO_CORE


@contextmanager
def mode_warning(mode: Mode):
    replacement = DEPRECATED_TO_CORE.get(mode)
    if replacement is None:
        yield
        return
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("instructor.v2.core.mode._deprecated_modes_warned", set())
        with pytest.warns(
            DeprecationWarning, match=rf"^Mode\.{mode.name} is deprecated.*Use Mode\.{replacement.name} "
        ) as warnings:
            yield
        assert len(warnings) == 1
