import os

import pytest

if not os.getenv("OPENAI_API_KEY"):
    pytest.skip("OPENAI_API_KEY environment variable not set", allow_module_level=True)

try:
    from openai import AsyncOpenAI, OpenAI
except ImportError:  # pragma: no cover - optional dependency
    pytest.skip("openai package is not installed", allow_module_level=True)


@pytest.fixture
def client():
    with OpenAI() as sdk:
        yield sdk


@pytest.fixture
async def aclient():
    async with AsyncOpenAI() as sdk:
        yield sdk


@pytest.fixture
def sdk(request, asynchronous):
    return request.getfixturevalue("aclient" if asynchronous else "client")
