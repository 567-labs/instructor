"""Set OPENAI_API_KEY before running this example."""

from pydantic import BaseModel

import instructor


class UserInfo(BaseModel):
    name: str
    age: int


if __name__ == "__main__":
    client = instructor.from_provider("openai/gpt-6-luna")
    user = client.create(
        UserInfo, [{"role": "user", "content": "Jason is 25 years old."}]
    )
    print(user.model_dump_json(indent=2))
