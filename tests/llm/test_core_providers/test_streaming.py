from collections.abc import Iterable
from typing import Literal

import pytest
from pydantic import BaseModel

from instructor.dsl.partial import Partial
from tests._models import User, turn

from .capabilities import skip_if_unsupported


class Weather(BaseModel):
    location: str
    temperature: int
    units: Literal["celsius", "fahrenheit"]


class SearchQuery(BaseModel):
    query: str
    category: str


async def test_partial_streaming(core_client):
    updates = await core_client.create(Partial[User], turn("Jason Liu is 30 years old"), stream=True)
    last = None
    async for item in updates:
        assert isinstance(item, User)
        last = item
    assert last is not None and (last.name, last.age) == ("Jason Liu", 30)


@pytest.mark.parametrize(
    "method,expected",
    [
        ("auto", [("Alice", 25), ("Bob", 30), ("Carol", 35)]),
        ("explicit", [("John", 20), ("Jane", 22)]),
        ("helper", [("Tom", 45), ("Jerry", 40)]),
    ],
)
async def test_iterable_streaming(core_client, method, expected):
    text = ", ".join(f"{name} ({age})" for name, age in expected)
    messages = turn(f"Extract all {len(expected)} users: {text}")
    if method == "helper":
        stream = core_client.chat.completions.create_iterable(messages, User)
    else:
        options = {"stream": True} if method == "explicit" else {}
        stream = await core_client.create(Iterable[User], messages, **options)
    users = [item async for item in stream]
    assert all(isinstance(user, User) for user in users)
    assert sorted((user.name, user.age) for user in users) == sorted(expected)


async def test_iterable_union_streaming(core_client):
    skip_if_unsupported(core_client.provider, "union_streaming")
    text = "Extract two records. Weather in NYC is 18 degrees celsius. Search query 'python tutorials' in category education."
    stream = await core_client.create(Iterable[Weather | SearchQuery], turn(text))
    items = [item async for item in stream]
    assert len(items) == 2
    assert any(isinstance(r, Weather) and r.temperature == 18 and r.units == "celsius" for r in items)
    assert any(isinstance(r, SearchQuery) and r.query.lower() == "python tutorials" for r in items)
