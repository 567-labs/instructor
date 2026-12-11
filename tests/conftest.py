import os
from contextlib import AbstractAsyncContextManager, AbstractContextManager, AsyncExitStack
from inspect import isawaitable
from pathlib import Path
from socket import socket

import pytest
from dotenv import load_dotenv
from hypothesis import settings

# SDK imports and coverage can interrupt a single generated case. Benchmark timing separately.
settings.register_profile("instructor", deadline=None)
settings.load_profile("instructor")

if not (os.getenv("CI") or os.getenv("INSTRUCTOR_ENV") == "CI"):
    load_dotenv()


def pytest_configure(config: pytest.Config) -> None:
    # LiteLLM imports must use the package's bundled pricing data in tests.
    environment = pytest.MonkeyPatch()
    environment.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    config.add_cleanup(environment.undo)


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    live_tests = Path(__file__).resolve().parent / "llm"
    for item in items:
        if item.path.is_relative_to(live_tests) or item.get_closest_marker("llm"):
            from tests.live import mark_live

            suite = (
                item.path.relative_to(live_tests).parts[0] if item.path.is_relative_to(live_tests) else item.path.stem
            )
            mark_live(item, suite.removeprefix("test_"))


def pytest_collection_finish(session: pytest.Session) -> None:
    """Every provider selected by a shared CI job must have runnable cases."""
    expression = os.environ.get("INSTRUCTOR_LIVE_TESTS")
    if not expression or session.config.getoption("lf", default=False):
        return
    available = {
        f"llm(provider='{mark.kwargs['provider']}')"
        for item in session.items
        if not item.get_closest_marker("skip")
        for mark in item.iter_markers("llm")
        if "provider" in mark.kwargs
    }
    if missing := set(expression.split(" or ")) - available:
        raise pytest.UsageError(f"No runnable cases for {sorted(missing)}")


@pytest.fixture(autouse=True)
def local_sdk_transport(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep local SDK tests on loopback, independent of the developer's HTTP proxy."""
    if request.node.get_closest_marker("llm") or request.config.getoption("--run-doc-examples", False):
        return
    connect = socket.connect

    def local(sock, address):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            raise AssertionError("Offline tests must mock the transport or use a loopback server")
        return connect(sock, address)

    monkeypatch.setattr(socket, "connect", local)
    for name in ("ALL_PROXY", "HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)


@pytest.fixture(scope="session", params=[False, True], ids=["sync", "async"])
def asynchronous(request: pytest.FixtureRequest) -> bool:
    """Run the same contract against both provider call paths."""
    return request.param


@pytest.fixture(scope="session", params=[False, True], ids=["retrieve", "download"])
def download(request: pytest.FixtureRequest) -> bool:
    """Run the same batch contract in memory and on disk."""
    return request.param


@pytest.fixture
async def own_sdk():
    async with AsyncExitStack() as stack:

        async def own(sdk):
            if isinstance(sdk, AbstractAsyncContextManager):
                await stack.enter_async_context(sdk)
            elif isinstance(sdk, AbstractContextManager):
                stack.enter_context(sdk)
            elif close := getattr(sdk, "aclose", None) or getattr(sdk, "close", None):

                async def finish():
                    if isawaitable(result := close()):
                        await result

                stack.push_async_callback(finish)
            return sdk

        yield own
