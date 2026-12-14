"""Plan CRM searches without running them."""

from typing import Literal

from openai import OpenAI
from pydantic import BaseModel

import instructor


class CRMSearch(BaseModel):
    source: Literal["personal", "business", "work_contacts", "all"]
    city_location: str
    search_description: str


class CRMSearchQuery(BaseModel):
    """Split a request into one semantic search per city and contact source."""

    queries: list[CRMSearch]


def query_crm(query: str) -> CRMSearchQuery:
    with OpenAI() as sdk:
        client = instructor.from_openai(sdk, model="gpt-6-luna")
        return client.create(CRMSearchQuery, [{"role": "user", "content": query}])


if __name__ == "__main__":
    query = "Find pottery businesses in San Francisco and my friends in Boston."
    print(query_crm(query).model_dump_json(indent=2))
