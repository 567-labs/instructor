from pydantic import BaseModel

import instructor


class UserDetails(BaseModel):
    name: str
    age: int


if __name__ == "__main__":
    client = instructor.from_provider("mistral/mistral-small-latest")
    print(client.create(UserDetails, [{"role": "user", "content": "Jason is 10"}]))
