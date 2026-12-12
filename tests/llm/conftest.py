from importlib import import_module

import pytest

import instructor
from tests.llm.shared_config import SPECS, model_for


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--run-decisions-live", action="store_true", help="Run paid Decisions tests with configured keys.")


@pytest.fixture
def sdk_types(provider):
    return import_module(f"{SPECS[provider].sdk_module}.types")


@pytest.fixture
def make_client(provider, own_sdk):
    async def create(asynchronous=False, *, model=None, **options):
        client = instructor.from_provider(model or model_for(provider), async_client=asynchronous, **options)
        sdk = await own_sdk(client.client)
        if asynchronous and client.provider is instructor.Provider.GENAI:
            await own_sdk(sdk.aio)
        return client

    return create


@pytest.fixture
async def client(make_client):
    return await make_client()
