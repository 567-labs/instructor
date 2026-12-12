"""Serve with uvicorn main:app after installing instructor[openai] and FastAPI."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

import instructor


class SearchRequest(BaseModel):
    body: str


class SearchQuery(BaseModel):
    title: str = Field(description="Question that the query answers")
    query: str = Field(description="Detailed semantic search query, including synonyms")


class SearchResponse(BaseModel):
    tasks: list[SearchQuery]


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncOpenAI() as sdk:
        app.state.client = instructor.from_openai(sdk)
        yield


app = FastAPI(lifespan=lifespan)


@app.post("/search")
async def search(request: SearchRequest) -> SearchResponse:
    return await app.state.client.create(
        model="gpt-6-luna",
        messages=[
            {
                "role": "system",
                "content": "Split the request into independent search queries.",
            },
            {"role": "user", "content": request.body},
        ],
        response_model=SearchResponse,
    )


if __name__ == "__main__":
    import json

    print(json.dumps(SearchResponse.model_json_schema(), indent=2))
