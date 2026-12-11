"""Both xAI entry points must identify the missing extra even in a full SDK install."""

import sys

import pytest

import instructor
from instructor.core import ClientError, ConfigurationError


def test_from_provider_xai_requires_optional_extra(monkeypatch, asynchronous):
    for suffix in ("", ".sync", ".sync.client", ".aio", ".aio.client"):
        monkeypatch.setitem(sys.modules, "xai_sdk" + suffix, None)
    with pytest.raises(ConfigurationError, match=r"instructor\[xai\]") as error:
        instructor.from_provider("xai/local", api_key="local", async_client=asynchronous)
    assert "uv pip install" in str(error.value)


def test_direct_from_xai_has_clear_error_when_sdk_missing(monkeypatch):
    from instructor.v2.providers.xai import client

    # Patching the namespace avoids importing the SDK via module __getattr__.
    for name in ("SyncClient", "AsyncClient", "xchat"):
        monkeypatch.setitem(vars(client), name, None)
    with pytest.raises(ClientError, match=r"instructor\[xai\]") as error:
        client.from_xai(object())  # ty: ignore[no-matching-overload] - deliberately invalid client
    assert "xai-sdk" in str(error.value)
