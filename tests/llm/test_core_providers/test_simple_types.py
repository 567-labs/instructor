import enum
from typing import Annotated, Literal

import pytest
from pydantic import Field

from tests._models import turn


class Color(enum.Enum):
    RED = "red"
    GREEN = "green"
    BLUE = "blue"


@pytest.mark.parametrize(
    "schema,prompt,expected",
    [
        (int, "Return the number 42", 42),
        (bool, "Is two greater than one?", True),
        (str, "Return exactly the lowercase words hello world", "hello world"),
        (Literal["red", "green", "blue"], "Select blue.", "blue"),
        (Annotated[int, Field(description="Number of tickets")], "I booked four tickets.", 4),
    ],
)
async def test_scalar(core_client, schema, prompt, expected):
    result = await core_client.create(schema, turn(prompt))
    assert type(result) is type(expected) and result == expected


@pytest.mark.llm(feature="typed")
async def test_union(core_client):
    result = await core_client.create(int | str, turn("Return the integer 42."))
    assert type(result) is int and result == 42


@pytest.mark.llm(feature="typed")
async def test_enum(core_client):
    assert await core_client.create(Color, turn("Pick the color green.")) is Color.GREEN
