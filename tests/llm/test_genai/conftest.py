"""Run only live Google requests behind the credential gate."""

import os

import pytest

import instructor
from tests.coverage._streams import resolve
from tests.coverage.client_cleanup import close_async_provider_client

if not os.getenv("GOOGLE_API_KEY"):
    pytest.skip("GOOGLE_API_KEY environment variable not set", allow_module_level=True)

pytest.importorskip("google.genai")


@pytest.fixture
def ask():
    model = (os.getenv("GOOGLE_GENAI_MODEL") or "gemini-3.8-flash").removeprefix("google/")

    async def create(
        schema, prompt=None, *, asynchronous=False, mode=instructor.Mode.GENAI_STRUCTURED_OUTPUTS, **options
    ):
        client = instructor.from_provider(f"google/{model}", mode=mode, async_client=asynchronous)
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
