import pytest


@pytest.fixture
def client():
    from openai import OpenAI

    with OpenAI() as sdk:
        yield sdk


@pytest.fixture
async def aclient():
    from openai import AsyncOpenAI

    async with AsyncOpenAI() as sdk:
        yield sdk


@pytest.fixture
def sdk(request, asynchronous):
    return request.getfixturevalue("aclient" if asynchronous else "client")
