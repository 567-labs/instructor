from contextlib import AsyncExitStack
from typing import Any

import openai
import pytest
from pydantic import BaseModel, ValidationInfo

import instructor
from instructor.cache import AutoCache
from instructor.v2.validation.async_validators import async_field_validator
from tests._models import Answer


class ValidatedAnswer(BaseModel):
    value: int

    @async_field_validator("value")
    async def limit(cls, value: int, info: ValidationInfo) -> int:
        if not info.context or value > info.context["limit"]:
            raise ValueError("current async limit exceeded")
        return value


class CountingCache(AutoCache):
    def __init__(self) -> None:
        super().__init__()
        self.misses = 0

    def get(self, key: str) -> Any:
        result = super().get(key)
        if result is None:
            self.misses += 1
        return result


def request(cache: CountingCache) -> dict[str, Any]:
    return {
        "model": "gpt-6-luna",
        "reasoning_effort": "none",
        "messages": [{"role": "user", "content": "Return the integer 42."}],
        "response_model": Answer,
        "cache": cache,
        "temperature": 0,
    }


async def test_async_validator_model_rejected_before_cache_lookup() -> None:
    cache = CountingCache()
    async with openai.AsyncOpenAI() as sdk:
        client = instructor.from_openai(sdk)
        kwargs = request(cache)
        kwargs["response_model"] = ValidatedAnswer
        with pytest.raises(ValueError, match="async validators are not supported"):
            await client.create(**kwargs, context={"limit": 20})
        assert cache.misses == 0


async def test_live_cache_namespaces(asynchronous):
    from tests.coverage._streams import resolve

    cache = CountingCache()
    options = request(cache)
    async with AsyncExitStack() as stack:
        clients = []
        for _ in range(2):
            sdk = (
                await stack.enter_async_context(openai.AsyncOpenAI())
                if asynchronous
                else stack.enter_context(openai.OpenAI())
            )
            clients.append(instructor.from_openai(sdk))
        a, b = clients
        shared = {"cache_namespace": "shared-release-test"}
        for client, namespace, misses in [(a, {}, 1), (a, {}, 1), (b, {}, 2), (a, shared, 3), (b, shared, 3)]:
            answer = await resolve(client.create(**options, **namespace), asynchronous)
            assert answer.value == 42 and cache.misses == misses
