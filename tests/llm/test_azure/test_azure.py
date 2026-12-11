"""Exercise Azure with both client types and a deployment selected by the operator."""

import os

import pytest
from openai import AsyncAzureOpenAI, AzureOpenAI

from instructor import Mode, from_azure
from tests._models import User, turn
from tests.coverage._streams import resolve


@pytest.mark.llm
@pytest.mark.skipif(
    not os.getenv("AZURE_OPENAI_API_KEY") or not os.getenv("AZURE_OPENAI_ENDPOINT"),
    reason="Azure deployment credentials are required for live tests",
)
@pytest.mark.parametrize(
    "sdk,mode,name,age",
    [
        (AzureOpenAI, Mode.TOOLS, "Jason", 25),
        (AzureOpenAI, Mode.JSON, "Bob", 42),
        (AsyncAzureOpenAI, Mode.TOOLS, "Alice", 30),
    ],
)
async def test_azure_extraction(own_sdk, sdk, mode, name, age):
    raw = await own_sdk(sdk(api_version=os.getenv("OPENAI_API_VERSION", "2024-10-21")))
    client = from_azure(raw, mode=mode)
    result = client.chat.completions.create(
        model=os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini"),
        messages=turn(f"Extract: {name} is {age} years old"),
        response_model=User,
    )
    user = await resolve(result, sdk is AsyncAzureOpenAI)
    assert isinstance(user, User)
    assert (user.name, user.age) == (name, age)
