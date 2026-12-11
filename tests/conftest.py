from contextlib import AbstractAsyncContextManager, AbstractContextManager, AsyncExitStack
from inspect import isawaitable
from pathlib import Path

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
