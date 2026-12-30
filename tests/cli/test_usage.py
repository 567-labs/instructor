"""Tests for instructor.cli.usage."""

import asyncio
from typing import Any

import pytest


class _FakeResponse:
    async def __aenter__(self) -> "_FakeResponse":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def json(self) -> dict[str, Any]:
        return {"data": []}


class _FakeClientSession:
    def __init__(self, recorded_headers: list[dict[str, str]]) -> None:
        self._recorded_headers = recorded_headers

    async def __aenter__(self) -> "_FakeClientSession":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    def get(self, _url: str, headers: dict[str, str]) -> _FakeResponse:
        self._recorded_headers.append(headers)
        return _FakeResponse()


def test_fetch_usage_reads_api_key_at_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    import instructor.cli.usage as usage

    monkeypatch.setattr(usage, "api_key", None)

    recorded_headers: list[dict[str, str]] = []
    monkeypatch.setattr(
        usage.aiohttp,
        "ClientSession",
        lambda: _FakeClientSession(recorded_headers),
    )

    monkeypatch.setenv("OPENAI_API_KEY", "runtime-key-1")
    asyncio.run(usage.fetch_usage("2026-01-01"))

    monkeypatch.setenv("OPENAI_API_KEY", "runtime-key-2")
    asyncio.run(usage.fetch_usage("2026-01-02"))

    assert recorded_headers == [
        {"Authorization": "Bearer runtime-key-1"},
        {"Authorization": "Bearer runtime-key-2"},
    ]


def test_fetch_usage_respects_module_api_key_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    import instructor.cli.usage as usage

    recorded_headers: list[dict[str, str]] = []
    monkeypatch.setattr(
        usage.aiohttp,
        "ClientSession",
        lambda: _FakeClientSession(recorded_headers),
    )
    monkeypatch.setattr(usage, "api_key", "override-key")

    asyncio.run(usage.fetch_usage("2026-01-01"))

    assert recorded_headers == [{"Authorization": "Bearer override-key"}]
