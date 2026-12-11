import os
from operator import attrgetter

import pytest

import instructor
from tests._models import User, turn
from tests.coverage._streams import collect_items, resolve

pytestmark = pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY is unavailable")


@pytest.fixture
async def client(asynchronous, own_sdk):
    openai = pytest.importorskip("openai")
    sdk = openai.AsyncOpenAI() if asynchronous else openai.OpenAI()
    return instructor.from_openai(await own_sdk(sdk), model="gpt-6-luna", reasoning_effort="none")


@pytest.mark.parametrize(
    "asynchronous,method",
    [
        (False, "create"),
        (False, "messages.create"),
        (False, "chat.completions.create"),
        (True, "chat.completions.create"),
    ],
)
async def test_public_create_alias(client, asynchronous, method):
    user = await resolve(attrgetter(method)(client)(User, turn("Jason is 10"), temperature=0), asynchronous)
    assert isinstance(user, User) and (user.name, user.age) == ("Jason", 10)


async def test_create_with_response(client, asynchronous):
    from openai.types.chat import ChatCompletion

    result = client.chat.completions.create_with_completion(turn("Jason is 10"), User, temperature=0)
    user, raw = await resolve(result, asynchronous)
    assert isinstance(user, User) and (user.name, user.age) == ("Jason", 10)
    assert isinstance(raw, ChatCompletion) and user._raw_response is raw


async def test_create_partial(client, asynchronous):
    stream = client.chat.completions.create_partial(User, turn("Jason is 10"), temperature=0)
    updates = await collect_items(stream, asynchronous)
    assert updates and all(isinstance(u, User) for u in updates)
    assert (updates[-1].name, updates[-1].age) == ("Jason", 10)


async def test_create_iterable(client, asynchronous):
    stream = client.chat.completions.create_iterable(turn("Alice is 25, Bob is 30"), User, temperature=0)
    users = await collect_items(stream, asynchronous)
    assert all(isinstance(u, User) for u in users)
    assert sorted((u.name, u.age) for u in users) == [("Alice", 25), ("Bob", 30)]
