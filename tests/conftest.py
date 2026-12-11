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

# Support .env for local development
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
        if item.path.is_relative_to(live_tests) and not item.get_closest_marker("llm"):
            item.add_marker(pytest.mark.llm)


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
