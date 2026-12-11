import os

import pytest

import instructor
from tests._models import User, turn
from tests.coverage._streams import resolve

pytestmark = pytest.mark.skipif(not os.getenv("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY is unavailable")


@pytest.mark.parametrize("asynchronous,raw", [(False, True), (False, False), (True, False)])
async def test_anthropic_messages(asynchronous, raw, own_sdk):
    anthropic = pytest.importorskip("anthropic")
    sdk = anthropic.AsyncAnthropic() if asynchronous else anthropic.Anthropic()
    await own_sdk(sdk)
    client = instructor.from_anthropic(sdk, max_tokens=1000, model="claude-haiku-5-5")
    messages = turn("Jason is 10")
    if raw:
        user, response = await resolve(client.messages.create_with_completion(messages, User), asynchronous)
        assert isinstance(response, anthropic.types.Message)
    else:
        user = await resolve(client.messages.create(User, messages), asynchronous)
    assert isinstance(user, User) and (user.name, user.age) == ("Jason", 10)
