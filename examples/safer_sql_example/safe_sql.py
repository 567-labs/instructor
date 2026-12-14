"""Translate a user lookup into one of two parameterized, read-only queries."""

from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field

from instructor import from_openai

QUERIES = {
    "id": "SELECT id, name FROM users WHERE id = ? LIMIT 10",
    "name": "SELECT id, name FROM users WHERE name = ? LIMIT 10",
}


class SQL(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    field: Literal["id", "name"]
    value: str = Field(max_length=128)

    def to_sql(self) -> tuple[str, tuple[str]]:
        return QUERIES[self.field], (self.value,)


def create_query(data: str) -> SQL:
    with OpenAI() as sdk:
        return from_openai(sdk, model="gpt-6-luna").create(
            response_model=SQL,
            messages=[
                {
                    "role": "system",
                    "content": "Extract the exact name or ID to look up.",
                },
                {"role": "user", "content": data},
            ],
        )


if __name__ == "__main__":
    # Check access before executing a query. Pass values separately to the driver.
    print(create_query("Find the user named Mina").to_sql())
