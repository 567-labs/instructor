import json
import os
from collections.abc import AsyncGenerator, Iterator
from contextlib import aclosing

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.responses import StreamingResponse

import instructor
from openai import AsyncOpenAI

app = FastAPI(title="Citation with Extraction")


class Fact(BaseModel):
    """One claim with supporting quotes from the source."""

    fact: str
    substring_quotes: list[str]

    def _get_span(self, quote: str, context: str) -> Iterator[tuple[int, int]]:
        if not quote.strip():
            return

        start = context.find(quote)
        if start >= 0:
            yield start, start + len(quote)
            return

        max_edits = min(3, len(quote) // 20)
        if max_edits:
            import regex

            pattern = f"(?b)(?:{regex.escape(quote)}){{e<={max_edits}}}"
            try:
                match = regex.search(pattern, context, timeout=0.05)
            except TimeoutError:
                return
            if match is not None:
                yield match.span()

    def get_spans(self, context: str) -> Iterator[tuple[int, int]]:
        for quote in self.substring_quotes:
            yield from self._get_span(quote, context)


class Question(BaseModel):
    context: str = Field(..., description="Context to extract answers from")
    query: str = Field(..., description="Question to answer")


def stream_extract(
    question: Question, client: instructor.AsyncInstructor
) -> AsyncGenerator[Fact, None]:
    return client.create_iterable(
        model="gpt-6-luna",
        response_model=Fact,
        messages=[
            {
                "role": "system",
                "content": "Use the supplied source. Quote a passage for each claim.",
            },
            {"role": "user", "content": question.context},
            {"role": "user", "content": question.query},
        ],
        max_completion_tokens=2000,
    )


def get_api_key(request: Request) -> str:
    if key := os.getenv("OPENAI_API_KEY"):
        return key
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    if scheme.lower() == "bearer" and token.strip():
        return token.strip()
    raise HTTPException(status_code=401, detail="Expected a bearer token")


@app.post("/extract", response_class=StreamingResponse)
async def extract(question: Question, openai_key: str = Depends(get_api_key)):
    async def generate():
        async with (
            AsyncOpenAI(api_key=openai_key) as sdk,
            aclosing(stream_extract(question, instructor.from_openai(sdk))) as facts,
        ):
            async for fact in facts:
                spans = list(fact.get_spans(question.context))
                if not spans:
                    continue
                resp = {
                    "body": fact.fact,
                    "spans": spans,
                    "citation": [question.context[a:b] for (a, b) in spans],
                }
                yield f"data: {json.dumps(resp)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")
