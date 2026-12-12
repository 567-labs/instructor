import openai
import pytest

import instructor
from instructor.cache import AutoCache
from tests._models import Answer, turn
from tests.coverage._streams import resolve


@pytest.mark.parametrize("namespace", [None, "", 123])
async def test_invalid_namespace_fails_before_sending(namespace, asynchronous, own_sdk):
    factory = openai.AsyncOpenAI if asynchronous else openai.OpenAI
    native = factory(api_key="test-only", base_url="http://127.0.0.1:1")
    await own_sdk(native)
    client = instructor.from_openai(native)
    with pytest.raises(ValueError, match="cache_namespace"):
        result = client.create(Answer, turn("42"), model="test", cache=AutoCache(), cache_namespace=namespace)
        await resolve(result, asynchronous)
