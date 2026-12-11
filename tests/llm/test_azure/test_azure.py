"""Exercise Azure with both client types and a deployment selected by the operator."""

import os

import pytest

from instructor import Mode
from tests._models import User, turn
from tests.coverage._streams import resolve


@pytest.mark.llm
@pytest.mark.parametrize("asynchronous,mode", [(False, Mode.TOOLS), (False, Mode.JSON), (True, Mode.TOOLS)])
async def test_azure_extraction(own_sdk, asynchronous, mode):
    from openai import AsyncAzureOpenAI, AzureOpenAI

    from instructor import from_azure

    sdk = AsyncAzureOpenAI if asynchronous else AzureOpenAI
    raw = await own_sdk(sdk(api_version=os.getenv("OPENAI_API_VERSION", "2024-10-21")))
    client = from_azure(raw, mode=mode)
    result = client.chat.completions.create(
        model=os.environ["AZURE_OPENAI_DEPLOYMENT"],
        messages=turn("Extract: Jason is 25 years old"),
        response_model=User,
    )
    user = await resolve(result, asynchronous)
    assert isinstance(user, User)
    assert (user.name, user.age) == ("Jason", 25)
