"""Run only live Google requests behind the credential gate."""

import os

import pytest

import instructor
from tests.coverage._streams import resolve
from tests.coverage.client_cleanup import close_async_provider_client
from tests.llm.shared_config import model_for


@pytest.fixture(scope="session")
def vertex():
    return dict(project=os.environ["GOOGLE_CLOUD_PROJECT"], location=os.getenv("GOOGLE_CLOUD_LOCATION", "global"))


@pytest.fixture
def ask():
    async def create(schema, prompt=None, *, asynchronous=False, mode=instructor.Mode.JSON, vertex=None, **options):
        backend = "google" if vertex is None else "vertexai"
        client = instructor.from_provider(model_for(backend), mode=mode, async_client=asynchronous, **(vertex or {}))
        assert client.client is not None
        try:
            turns = options.pop("messages", [{"role": "user", "content": prompt}])
            value = client.create(response_model=schema, messages=turns, **options)
            result = await resolve(value, asynchronous)
            assert isinstance(result, schema)
            return result
        finally:
            if asynchronous:
                await close_async_provider_client(client.client.aio)
            await close_async_provider_client(client.client)

    return create
