"""Run only live Google requests behind the credential gate."""

import os

import pytest

import instructor
from tests.coverage._streams import resolve
from tests.coverage.client_cleanup import close_async_provider_client

pytest.importorskip("google.genai")


@pytest.fixture(scope="session")
def vertex():
    import google.auth
    from google.auth.exceptions import DefaultCredentialsError

    try:
        credentials, project = google.auth.default()
    except DefaultCredentialsError:
        pytest.skip("Vertex AI requires application default credentials")
    if not project:
        pytest.skip("Vertex AI requires a Google Cloud project")
    return dict(project=project, credentials=credentials, location=os.getenv("GOOGLE_CLOUD_LOCATION", "global"))


@pytest.fixture
def ask():
    model = (os.getenv("GOOGLE_GENAI_MODEL") or "gemini-3.8-flash").removeprefix("google/")

    async def create(schema, prompt=None, *, asynchronous=False, mode=instructor.Mode.JSON, vertex=None, **options):
        if vertex is None and not os.getenv("GOOGLE_API_KEY"):
            pytest.skip("GOOGLE_API_KEY environment variable not set")
        backend = "google" if vertex is None else "vertexai"
        client = instructor.from_provider(f"{backend}/{model}", mode=mode, async_client=asynchronous, **(vertex or {}))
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
