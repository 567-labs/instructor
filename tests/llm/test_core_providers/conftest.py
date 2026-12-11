import pytest

import instructor
from tests.llm.shared_config import pytest_generate_tests as pytest_generate_tests


@pytest.fixture
async def core_client(provider_config, own_sdk):
    model, mode = provider_config
    client = instructor.from_provider(model, mode=mode, async_client=True)
    await own_sdk(client.client)
    if client.provider is instructor.Provider.GENAI:
        await own_sdk(client.client.aio)
    return client
