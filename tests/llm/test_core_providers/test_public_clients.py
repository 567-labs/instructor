"""Factory and SDK wrappers must agree without issuing a discovery request."""

import pytest
from pydantic import BaseModel

import instructor
from instructor.models import _EXAMPLES
from instructor.v2.core.provider_specs import ALIAS_TO_PROVIDER, PROVIDER_SPECS
from tests._models import User, turn
from tests.coverage._streams import collect_items, resolve


@pytest.fixture
async def wrapped(provider, asynchronous, own_sdk):
    model = "mistral/mistral-large-latest" if provider == "mistral" else _EXAMPLES[provider]
    auto = instructor.from_provider(model, async_client=asynchronous)
    sdk = await own_sdk(auto.client)
    spec = PROVIDER_SPECS[ALIAS_TO_PROVIDER[provider]]
    assert spec.from_function
    options = {"reasoning_effort": "none"} if provider == "openai" else {"max_tokens": 1000}
    if provider != "anthropic":
        options["temperature"] = 0
    client = getattr(instructor, spec.from_function)(sdk, model=model.partition("/")[2], **options)
    assert client.provider is auto.provider is spec.client_provider
    assert client.mode is auto.mode and client.client is sdk
    assert client.create == client.messages.create == client.chat.completions.create
    return client


@pytest.mark.parametrize(
    "provider,asynchronous,raw",
    [
        pytest.param(
            provider,
            asynchronous,
            raw,
            id=f"{provider}-{'async' if asynchronous else 'sync'}-{'raw' if raw else 'typed'}",
        )
        for asynchronous, raw, providers in (
            (False, False, ("openai", "anthropic", "mistral", "cohere")),
            (True, False, ("openai", "anthropic")),
            (False, True, ("openai", "anthropic", "mistral")),
            (True, True, ("openai",)),
        )
        for provider in providers
    ],
)
async def test_sdk_wrapper(wrapped, provider, asynchronous, raw):
    messages = turn("Jason is 10")
    if raw:
        user, completion = await resolve(wrapped.messages.create_with_completion(messages, User), asynchronous)
        assert completion is not None and user._raw_response is completion
        if provider == "openai":
            from openai.types.chat import ChatCompletion

            assert isinstance(completion, ChatCompletion)
        if provider == "anthropic":
            from anthropic.types import Message

            assert isinstance(completion, Message)
    else:
        user = await resolve(wrapped.messages.create(User, messages), asynchronous)
    assert isinstance(user, User) and (user.name, user.age) == ("Jason", 10)


@pytest.mark.parametrize("provider", ["openai"])
@pytest.mark.parametrize("many", [True, False], ids=["items", "snapshots"])
async def test_sdk_stream(wrapped, asynchronous, many):
    method = wrapped.create_iterable if many else wrapped.create_partial
    messages = turn("Alice is 25, Bob is 30" if many else "Alice is 25")
    updates = await collect_items(method(messages=messages, response_model=User), asynchronous)
    assert updates and all(isinstance(item, User) for item in updates)
    values = [(item.name, item.age) for item in (updates if many else updates[-1:])]
    assert sorted(values) == ([("Alice", 25), ("Bob", 30)] if many else [("Alice", 25)])


@pytest.mark.parametrize("provider", ["cohere"])
async def test_nested_members(wrapped, asynchronous):
    class Person(BaseModel):
        name: str
        country_of_origin: str

    class Group(BaseModel):
        group_name: str
        members: list[Person]

    names = ["John Lennon", "Paul McCartney", "George Harrison", "Ringo Starr"]
    messages = turn("Extract The Beatles from England. List members in order: " + ", ".join(names))
    group = await resolve(wrapped.messages.create(Group, messages), asynchronous)
    assert isinstance(group, Group) and group.group_name == "The Beatles"
    assert [member.name for member in group.members] == names
    assert all(member.country_of_origin for member in group.members)
