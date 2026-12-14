"""Azure resource routing and authentication using the installed OpenAI SDK."""

import openai
import pytest

import instructor
from instructor import Mode, Provider
from instructor.v2.core.errors import ConfigurationError
from tests._models import turn
from tests.coverage._openai import function_response
from tests.coverage._streams import resolve
from tests.openai_http import AsyncClient, Client, MockTransport, Request, Response, chat_reply, connected
from tests.v2._answers import User
from tests.v2._modes import mode_warning


@pytest.mark.parametrize(
    "url,version,path,key,value",
    [
        ("https://resource.openai.azure.com", "2024-10-21", "deployments/contact-deployment", "api-key", "local-only"),
        ("https://resource.services.ai.azure.com/openai/v1/", None, "v1", "Authorization", "Bearer local-only"),
    ],
    ids=["azure", "foundry"],
)
async def test_azure_routing_and_credentials(asynchronous, url, version, path, key, value):
    bodies = []
    reply = chat_reply(bodies, User(name="Avery"))

    def handler(request: Request) -> Response:
        assert request.url.path == f"/openai/{path}/chat/completions"
        assert request.url.params.get("api-version") == version
        assert request.headers[key] == value
        return reply(request)

    async with connected(url, asynchronous, handler, azure_version=version) as sdk:
        client = instructor.from_azure(sdk, mode=Mode.JSON, model="contact-deployment")
        assert client.provider is Provider.AZURE_OPENAI
        result = client.create(User, turn("Avery"))
        assert (await resolve(result, asynchronous)).name == "Avery"
        assert [r["model"] for r in bodies] == ["contact-deployment"]


@pytest.mark.parametrize("prefix", ["azure", "azure_openai"])
@pytest.mark.parametrize(
    "options,auth",
    [
        ({"api_key": "unit-key"}, ("unit-key", None)),
        ({"azure_ad_token": "unit-entra-token"}, (None, "Bearer unit-entra-token")),
        ({"azure_ad_token_provider": lambda: "unit-entra-token"}, (None, "Bearer unit-entra-token")),
        ({}, (None, "Bearer unit-ambient-token")),
    ],
    ids=["key", "token", "provider", "environment"],
)
async def test_azure_aliases_and_entra_credentials(prefix, monkeypatch, asynchronous, options, auth, own_sdk):
    model = f"{prefix}/contact-deployment"
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_AD_TOKEN", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unit-unrelated-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://resource.openai.azure.com")
    with pytest.raises(ConfigurationError, match="AZURE_OPENAI_API_KEY"):
        instructor.from_provider(model)

    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "unit-another-principal")
    monkeypatch.setenv("AZURE_OPENAI_AD_TOKEN", "unit-ambient-token")
    monkeypatch.setenv("OPENAI_API_VERSION", "unit-api-version")

    def handler(request: Request) -> Response:
        assert request.url.path == "/openai/responses"
        assert request.url.params["api-version"] == "unit-api-version"
        assert (request.headers.get("api-key"), request.headers.get("Authorization")) == auth
        assert request.headers["X-Tenant"] == "private"
        assert request.url.params["trace"] == "test"
        assert b"private" not in request.content
        reply = function_response("contact-deployment", "User", '{"name":"Avery"}', status="completed")
        return Response(200, json=reply.model_dump(mode="json"))

    http, sdk = (AsyncClient, openai.AsyncAzureOpenAI) if asynchronous else (Client, openai.AzureOpenAI)
    account = dict(organization="org", default_headers={"X-Tenant": "private"}, default_query={"trace": "test"})
    credentials = dict(api_key=None, azure_ad_token=None, azure_ad_token_provider=None)
    client = instructor.from_provider(
        model,
        async_client=asynchronous,
        mode=Mode.RESPONSES_TOOLS,
        max_retries=0,
        http_client=await own_sdk(http(transport=MockTransport(handler))),
        **(account | credentials | options),
    )
    assert client.provider is Provider.AZURE_OPENAI
    assert isinstance(client.client, sdk)
    assert client.client.organization == "org"
    assert client.kwargs.keys().isdisjoint(account | credentials)
    result = client.create(response_model=User, messages=turn("Avery"), max_retries=0)
    assert (await resolve(result, asynchronous)).name == "Avery"


@pytest.mark.parametrize(
    "old,new",
    [
        (Mode.FUNCTIONS, Mode.TOOLS),
        (Mode.TOOLS_STRICT, Mode.TOOLS),
        (Mode.JSON_O1, Mode.JSON_SCHEMA),
        (Mode.AZURE_TOOLS, Mode.TOOLS),
        (Mode.AZURE_JSON, Mode.JSON),
        (Mode.RESPONSES_TOOLS_WITH_INBUILT_TOOLS, Mode.RESPONSES_TOOLS),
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
