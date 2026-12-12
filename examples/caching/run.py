"""Reuse an extraction without making another request. Requires instructor[openai]."""

from openai import OpenAI
from pydantic import BaseModel

from instructor import Message, from_openai
from instructor.cache import AutoCache


class UserDetail(BaseModel):
    name: str
    age: int


def extract_twice(sdk: OpenAI) -> UserDetail:
    client = from_openai(sdk, model="gpt-6-luna", cache=AutoCache())
    messages: list[Message] = [{"role": "user", "content": "Mina is 32 years old."}]
    first = client.create(response_model=UserDetail, messages=messages)
    second = client.create(response_model=UserDetail, messages=messages)
    assert first == second
    return second


if __name__ == "__main__":
    with OpenAI() as sdk:
        print(extract_twice(sdk))
