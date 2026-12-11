from enum import Enum
from typing import Literal

import pytest
from pydantic import BaseModel


class User(BaseModel):
    first_name: str
    age: int


class UserList(BaseModel):
    items: list[User]


class Options(Enum):
    A = "A"
    B = "B"
    C = "C"


@pytest.mark.parametrize(
    "schema,choices",
    [(Literal["1231", "212", "331"], ["1231", "212", "331"]), (Options, list(Options)), (bool, [True, False])],
)
async def test_scalar(writer, schema, choices):
    result = await writer(schema, "Return a valid choice from the supplied schema.")
    assert type(result) is type(choices[0])
    assert result in choices


@pytest.mark.parametrize("name,age", [("Jason", 10), ("Alice", 25), ("Bob", 35)])
async def test_extract_user(writer, name, age):
    result = await writer(User, f"{name} is {age}")
    assert isinstance(result, User) and (result.first_name, result.age) == (name, age)


async def test_templated_user(writer, asynchronous):
    name, age = ("Yan", 27) if asynchronous else ("Jason", 25)
    text = "{{name}} is {{age}} and lives in Berlin." if asynchronous else "{{name}} is {{age}} years old."
    result = await writer(User, text, context={"name": name, "age": age}, asynchronous=asynchronous)
    assert isinstance(result, User) and (result.first_name, result.age) == (name, age)


async def test_templated_list(writer):
    users = [{"name": "Jason", "age": 25}, {"name": "Elizabeth", "age": 12}, {"name": "Chris", "age": 27}]
    prompt = "Extract all users.\n{% for user in users %}{{user.name}} is {{user.age}}.\n{% endfor %}"
    result = await writer(UserList, prompt, context={"users": users})
    assert isinstance(result, UserList) and isinstance(result.items, list)
    assert sorted((user.first_name, user.age) for user in result.items) == sorted((u["name"], u["age"]) for u in users)
