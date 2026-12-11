"""Live calls accept retry limits. Offline tests force failures and count attempts."""

import pytest
from pydantic import BaseModel, Field, field_validator

from tests._models import turn


class ValidatedUser(BaseModel):
    name: str
    age: int = Field(ge=0, le=120)

    @field_validator("name")
    @classmethod
    def name_must_have_content(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Name must not be empty")
        return v.strip()


@pytest.mark.parametrize("name,age,retries", [("John Smith", 30, 3), ("Sarah Johnson", 25, 2)])
async def test_max_retries_parameter(core_client, name, age, retries):
    result = await core_client.create(ValidatedUser, turn(f"{name} is {age} years old"), max_retries=retries)
    assert isinstance(result, ValidatedUser) and (result.name, result.age) == (name, age)
