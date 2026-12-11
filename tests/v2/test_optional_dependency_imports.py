from __future__ import annotations

import pytest

from instructor.v2.core.errors import ClientError


def test_anthropic_factory_reports_missing_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    anthropic_client = pytest.importorskip("instructor.v2.providers.anthropic.client")
    monkeypatch.setattr(anthropic_client, "anthropic", None)

    with pytest.raises(ClientError, match="anthropic is not installed"):
        anthropic_client.from_anthropic(object())
