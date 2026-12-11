from typing import Any

import pytest
from pydantic import BaseModel, ValidationInfo

import instructor
from instructor.cache import AutoCache
from instructor.models import _OPENAI_MODEL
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
        "model": _OPENAI_MODEL,
        "reasoning_effort": "none",
        "messages": [{"role": "user", "content": "Return the integer 42."}],
        "response_model": Answer,
        "cache": cache,
        "temperature": 0,
    }


async def test_async_validator_model_rejected_before_cache_lookup(aclient):
    cache = CountingCache()
    options = request(cache)
    options["response_model"] = ValidatedAnswer
    with pytest.raises(ValueError, match="async validators are not supported"):
        await instructor.from_openai(aclient).create(**options, context={"limit": 20})
    assert cache.misses == 0


async def test_live_cache_namespaces(sdk, asynchronous, own_sdk):
    from tests.coverage._streams import resolve

    cache = CountingCache()
    options = request(cache)
    first = instructor.from_openai(sdk)
    second = instructor.from_openai(await own_sdk(type(sdk)()))
    shared = {"cache_namespace": "shared-release-test"}
    for client, namespace, misses in [
        (first, {}, 1),
        (first, {}, 1),
        (second, {}, 2),
        (first, shared, 3),
        (second, shared, 3),
    ]:
        answer = await resolve(client.create(**options, **namespace), asynchronous)
        assert answer.value == 42 and cache.misses == misses
