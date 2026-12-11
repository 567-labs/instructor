"""Small shared records for provider wire contracts."""

from collections.abc import Sequence

from pydantic import BaseModel

from instructor import Message


class User(BaseModel):
    name: str
    age: int


class Answer(BaseModel):
    value: int


def turn(content: str | Sequence[object]) -> list[Message]:
    return [{"role": "user", "content": content}]
