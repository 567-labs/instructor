import pytest

import instructor
from tests.llm.shared_config import pytest_generate_tests as pytest_generate_tests


@pytest.fixture
def make_client(own_sdk):
    async def create(model, *, async_client, **options):
        client = instructor.from_provider(model, async_client=async_client, **options)
        await own_sdk(client.client)
        if async_client and client.provider is instructor.Provider.GENAI:
            await own_sdk(client.client.aio)
        return client

    return create


@pytest.fixture
async def core_client(provider_config, make_client):
    model, mode = provider_config
    return await make_client(model, mode=mode, async_client=True)
