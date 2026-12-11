import enum
from typing import Annotated, Literal

import pytest
from pydantic import Field

from tests._models import turn

from .capabilities import skip_if_unsupported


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


async def test_union(core_client):
    skip_if_unsupported(core_client.provider, "union_types")
    result = await core_client.create(int | str, turn("Return the integer 42."))
    assert type(result) is int and result == 42


async def test_enum(core_client):
    skip_if_unsupported(core_client.provider, "enum_types")
    assert await core_client.create(Color, turn("Pick the color green.")) is Color.GREEN
