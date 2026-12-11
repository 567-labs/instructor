"""Extract a company and the facts in a supplied description."""

from groq import Groq
from pydantic import BaseModel

import instructor


class Company(BaseModel):
    name: str
    facts: list[str]


def extract_company(text: str) -> Company:
    with Groq() as sdk:
        client = instructor.from_groq(sdk, mode=instructor.Mode.JSON_SCHEMA)
        return client.create(
            model="openai/gpt-oss-20b",
            response_model=Company,
            messages=[
                {"role": "system", "content": "List only facts in the supplied text."},
                {"role": "user", "content": text},
            ],
        )


if __name__ == "__main__":
    print(extract_company("Birch sells tea and opened in 2024.").model_dump_json())
