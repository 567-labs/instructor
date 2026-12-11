"""Exercise the public factory against each explicitly configured provider."""

import pytest

from instructor import from_provider
from instructor.core.exceptions import IncompleteOutputException
from tests._models import User, turn
from tests.coverage._streams import resolve
from tests.llm.shared_config import model_for

PROVIDERS = (
    "anthropic google openai azure_openai mistral cohere perplexity groq writer cerebras deepseek fireworks vertexai"
).split()


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.llm
async def test_user_extraction(own_sdk, provider, asynchronous):
    client = from_provider(model_for(provider), async_client=asynchronous)
    await own_sdk(client.client)
    call = client.create(
        messages=turn("Ivan is 28 and lives in Singapore. Extract it as a user object"), response_model=User
    )
    user = await resolve(call, asynchronous)
    assert isinstance(user, User)
    assert (user.name.lower(), user.age) == ("ivan", 28)


@pytest.mark.llm(provider="anthropic")
async def test_additional_kwargs_passed(own_sdk):
    client = from_provider(model_for("anthropic"), max_tokens=10)
    await own_sdk(client.client)
    with pytest.raises(IncompleteOutputException):
        client.create(messages=turn("Write a paragraph about Paris."), response_model=str)
