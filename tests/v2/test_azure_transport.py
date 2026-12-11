"""Azure resource routing and authentication using the installed OpenAI SDK."""

from contextlib import AsyncExitStack

import openai
import pytest
from pydantic import BaseModel

import instructor
from instructor.v2.core.errors import ConfigurationError
from instructor.v2.core.providers import Provider
from tests.coverage._openai import function_response
from tests.coverage._streams import resolve
from tests.openai_http import AsyncClient, Client, MockTransport, Request, Response, chat_reply, connected
from tests.v2._modes import mode_warning


class Contact(BaseModel):
    name: str


@pytest.mark.parametrize("foundry", [False, True])
async def test_azure_routing_and_credentials(asynchronous, foundry):
    bodies = []
    reply = chat_reply(bodies, Contact(name="Avery"))
    url = "https://resource.services.ai.azure.com/openai/v1/" if foundry else "https://resource.openai.azure.com"
    version = None if foundry else "2024-10-21"

    def handler(request: Request) -> Response:
        if foundry:
            assert request.url.path == "/openai/v1/chat/completions"
            assert request.headers["Authorization"] == "Bearer local-only"
        else:
            assert request.url.path == "/openai/deployments/contact-deployment/chat/completions"
            assert request.url.params["api-version"] == version
            assert request.headers["api-key"] == "local-only"
        return reply(request)

    async with connected(url, asynchronous, handler, azure_version=version) as sdk:
        client = instructor.from_azure(sdk, mode=instructor.Mode.JSON, model="contact-deployment")
        assert client.provider is Provider.AZURE_OPENAI
        result = client.create(Contact, [{"role": "user", "content": "Avery"}])
        assert (await resolve(result, asynchronous)).name == "Avery"
        assert [r["model"] for r in bodies] == ["contact-deployment"]


@pytest.mark.parametrize("prefix", ["azure", "azure_openai"])
@pytest.mark.parametrize("credential", ["key", "token", "provider", "environment"])
async def test_azure_aliases_and_entra_credentials(prefix, monkeypatch, asynchronous, credential):
    for key in ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_AD_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unit-unrelated-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://resource.openai.azure.com")
    with pytest.raises(ConfigurationError, match="AZURE_OPENAI_API_KEY"):
        instructor.from_provider(f"{prefix}/contact-deployment")

    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "unit-another-principal")
    monkeypatch.setenv("AZURE_OPENAI_AD_TOKEN", "unit-ambient-token")
    monkeypatch.setenv("OPENAI_API_VERSION", "unit-api-version")

    def handler(request: Request) -> Response:
        assert request.url.path == "/openai/responses"
        assert request.url.params["api-version"] == "unit-api-version"
        if credential == "key":
            assert request.headers["api-key"] == "unit-key"
            assert "Authorization" not in request.headers
        else:
            token = "unit-ambient-token" if credential == "environment" else "unit-entra-token"
            assert request.headers["Authorization"] == f"Bearer {token}"
            assert "api-key" not in request.headers
        assert request.headers["X-Tenant"] == "private"
        assert request.url.params["trace"] == "test"
        assert b"private" not in request.content
        reply = function_response("contact-deployment", "Contact", '{"name":"Avery"}', status="completed")
        return Response(200, json=reply.model_dump(mode="json"))

    async with AsyncExitStack() as stack:
        transport = MockTransport(handler)
        http = (
            await stack.enter_async_context(AsyncClient(transport=transport))
            if asynchronous
            else stack.enter_context(Client(transport=transport))
        )
        client = instructor.from_provider(
            f"{prefix}/contact-deployment",
            max_retries=0,
            api_key="unit-key" if credential == "key" else None,
            azure_ad_token="unit-entra-token" if credential == "token" else None,
            azure_ad_token_provider=(lambda: "unit-entra-token") if credential == "provider" else None,
            organization="org",
            default_headers={"X-Tenant": "private"},
            default_query={"trace": "test"},
            http_client=http,
            async_client=asynchronous,
            mode=instructor.Mode.RESPONSES_TOOLS,
        )
        assert client.provider is Provider.AZURE_OPENAI
        assert isinstance(client.client, openai.AsyncAzureOpenAI if asynchronous else openai.AzureOpenAI)
        assert client.client.organization == "org"
        assert not {"organization", "default_headers", "default_query"}.intersection(client.kwargs)
        result = client.create(response_model=Contact, messages=[{"role": "user", "content": "Avery"}], max_retries=0)
        assert (await resolve(result, asynchronous)).name == "Avery"


@pytest.mark.parametrize(
    "old,new",
    [
        (instructor.Mode.FUNCTIONS, instructor.Mode.TOOLS),
        (instructor.Mode.TOOLS_STRICT, instructor.Mode.TOOLS),
        (instructor.Mode.JSON_O1, instructor.Mode.JSON_SCHEMA),
        (instructor.Mode.AZURE_TOOLS, instructor.Mode.TOOLS),
        (instructor.Mode.AZURE_JSON, instructor.Mode.JSON),
        (instructor.Mode.RESPONSES_TOOLS_WITH_INBUILT_TOOLS, instructor.Mode.RESPONSES_TOOLS),
    ],
)
def test_azure_normalizes_legacy_modes(old, new):
    with openai.AzureOpenAI(
        api_key="unit-azure-key", azure_endpoint="https://resource.openai.azure.com", api_version="2024-10-21"
    ) as sdk:
        with mode_warning(old):
            assert instructor.from_azure(sdk, mode=old).mode is new


def test_public_azure_factory_imports_are_identical() -> None:
    from instructor.providers.azure import from_azure as legacy
    from instructor.providers.azure.client import from_azure as legacy_client
    from instructor.v2.providers.azure import from_azure
    from instructor.v2.providers.azure.client import from_azure as canonical

    assert legacy is legacy_client is from_azure is canonical


def test_ambiguous_explicit_azure_credentials_fail_before_a_request():
    with pytest.raises(ConfigurationError, match="only one of api_key"):
        instructor.from_provider("azure/example", api_key="dummy", azure_ad_token_provider=lambda: "dummy")
