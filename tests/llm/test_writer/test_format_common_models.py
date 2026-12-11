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
    "schema,prompt,expected",
    [
        (Literal["1231", "212", "331"], "Return 212.", "212"),
        (Options, "Select B.", Options.B),
        (bool, "Is 3 > 2?", True),
    ],
)
async def test_scalar(writer, schema, prompt, expected):
    result = await writer(schema, prompt)
    assert type(result) is type(expected) and result == expected


@pytest.mark.parametrize("asynchronous,template", [(False, False), (False, True), (True, True)])
async def test_extract_user(writer, asynchronous, template):
    text = "{{name}} is {{age}}" if template else "Yan is 27"
    context = {"name": "Yan", "age": 27} if template else None
    result = await writer(User, text, context=context, asynchronous=asynchronous)
    assert isinstance(result, User) and (result.first_name, result.age) == ("Yan", 27)


async def test_templated_list(writer):
    users = [{"name": "Jason", "age": 25}, {"name": "Elizabeth", "age": 12}, {"name": "Chris", "age": 27}]
    prompt = "Extract all users.\n{% for user in users %}{{user.name}} is {{user.age}}.\n{% endfor %}"
    result = await writer(UserList, prompt, context={"users": users})
    assert isinstance(result, UserList) and isinstance(result.items, list)
    assert sorted((user.first_name, user.age) for user in result.items) == sorted((u["name"], u["age"]) for u in users)
