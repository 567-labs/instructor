"""Keep Claude's web search available while extracting JSON and citation links."""

from anthropic import Anthropic
from pydantic import BaseModel, HttpUrl

import instructor


class Citation(BaseModel):
    id: int
    url: HttpUrl


class Response(BaseModel):
    citations: list[Citation]
    response: str


def search(question: str) -> Response:
    with Anthropic() as sdk:
        client = instructor.from_anthropic(sdk, mode=instructor.Mode.JSON)
        return client.create(
            model="claude-haiku-5-5",
            response_model=Response,
            max_tokens=4096,
            tools=[
                {"type": "web_search_20250305", "name": "web_search", "max_uses": 3}
            ],
            messages=[
                {
                    "role": "system",
                    "content": "Search the web. Cite sources using [id] in your response.",
                },
                {"role": "user", "content": question},
            ],
        )


if __name__ == "__main__":
    print(search("Who won the most recent UFC main event?").model_dump_json(indent=2))
