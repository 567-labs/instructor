"""Set ANTHROPIC_API_KEY before running this example."""

from pydantic import BaseModel

import instructor


class Properties(BaseModel):
    key: str
    value: str


class User(BaseModel):
    name: str
    age: int
    properties: list[Properties]


if __name__ == "__main__":
    client = instructor.from_provider("anthropic/claude-haiku-5-5")
    user = client.create(
        User, [{"role": "user", "content": "Morgan, age 32, has a purple bicycle."}]
    )
    print(user.model_dump_json(indent=2))
