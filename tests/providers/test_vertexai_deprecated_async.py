import warnings
from unittest.mock import MagicMock

import pytest

from instructor import AsyncInstructor, Instructor, from_vertexai
from instructor.core.exceptions import ConfigurationError


@pytest.fixture
def model():
    gm = pytest.importorskip("vertexai.generative_models")
    return MagicMock(spec=gm.GenerativeModel)


def test_deprecated_async_selects_async_client(model):
    with pytest.warns(DeprecationWarning, match="'_async' is deprecated"):
        client = from_vertexai(model, _async=True)
    assert isinstance(client, AsyncInstructor)


def test_deprecated_async_false_selects_sync_client(model):
    with pytest.warns(DeprecationWarning, match="'_async' is deprecated"):
        client = from_vertexai(model, _async=False)
    assert isinstance(client, Instructor)
    assert not isinstance(client, AsyncInstructor)


def test_default_omitted_async_returns_sync_without_deprecation_warning(model):
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", DeprecationWarning)
        client = from_vertexai(model)
    assert isinstance(client, Instructor)
    assert not isinstance(client, AsyncInstructor)
    assert not [w for w in recorded if issubclass(w.category, DeprecationWarning)]


@pytest.mark.parametrize(
    "config",
    [
        pytest.param({"_async": True, "use_async": True}, id="explicit-async"),
        pytest.param({"_async": True, "use_async": False}, id="explicit-sync"),
        pytest.param(
            {"_async": False, "use_async": True}, id="deprecated-false-explicit-async"
        ),
        pytest.param(
            {"_async": False, "use_async": False}, id="deprecated-false-explicit-sync"
        ),
    ],
)
def test_conflicting_async_options(model, config):
    with pytest.raises(ConfigurationError, match="Cannot provide both"):
        from_vertexai(model, **config)
