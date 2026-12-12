"""Turn a request into typed search queries for review."""

from typing import Literal

from openai import OpenAI
from pydantic import BaseModel

import instructor


class Search(BaseModel):
    search_title: str
    query: str
    type: Literal["video", "email"]


class MultiSearch(BaseModel):
    """Split the request into individual searches and select a source for each."""

    searches: list[Search]


def segment(data: str) -> MultiSearch:
    with OpenAI() as sdk:
        client = instructor.from_openai(sdk, model="gpt-6-luna")
        return client.create(MultiSearch, [{"role": "user", "content": data}])


if __name__ == "__main__":
    plan = segment(
        "Find the video from last week's workshop and the email about our GDPR policy."
    )
    print(plan.model_dump_json(indent=2))
