"""Rank each input exactly once. Requires instructor[openai,templates]."""

import instructor
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationInfo, field_validator


class Label(BaseModel):
    chunk_id: str
    relevancy: int = Field(ge=0, le=10)
    reason: str = Field(description="Brief evidence for this score from the chunk.")


class RerankedResults(BaseModel):
    labels: list[Label]

    @field_validator("labels")
    @classmethod
    def sort_labels(cls, labels: list[Label], info: ValidationInfo) -> list[Label]:
        chunks = (info.context or {}).get("chunks", [])
        order = {chunk["id"]: i for i, chunk in enumerate(chunks)}
        if (
            len(labels) != len(chunks)
            or len(chunks) != len(order)
            or {label.chunk_id for label in labels} != order.keys()
        ):
            raise ValueError("Return each input chunk ID exactly once")
        return sorted(labels, key=lambda x: (-x.relevancy, order[x.chunk_id]))


def rerank_results(query: str, chunks: list[dict[str, str]]) -> RerankedResults:
    if len({chunk["id"] for chunk in chunks}) != len(chunks):
        raise ValueError("Input chunk IDs must be unique")
    if not chunks:
        return RerankedResults(labels=[])
    with OpenAI() as sdk:
        return instructor.from_openai(sdk).create(
            model="gpt-6-luna",
            response_model=RerankedResults,
            messages=[
                {
                    "role": "system",
                    "content": "Score each chunk from 0 to 10 for relevance to the query. Use every ID exactly once.",
                },
                {
                    "role": "user",
                    "content": "Query: {{ query }}\nChunks: {{ chunks | tojson }}",
                },
            ],
            context={"query": query, "chunks": chunks},
        )


def main():
    # Sample query and chunks
    query = "What are the health benefits of regular exercise?"
    chunks = [
        {
            "id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
            "text": "Regular exercise can improve cardiovascular health and reduce the risk of heart disease.",
        },
        {
            "id": "b2c3d4e5-f6g7-8901-bcde-fg2345678901",
            "text": "The price of gym memberships varies widely depending on location and facilities.",
        },
        {
            "id": "c3d4e5f6-g7h8-9012-cdef-gh3456789012",
            "text": "Exercise has been shown to boost mood and reduce symptoms of depression and anxiety.",
        },
        {
            "id": "d4e5f6g7-h8i9-0123-defg-hi4567890123",
            "text": "Proper nutrition is essential for maintaining a healthy lifestyle.",
        },
        {
            "id": "e5f6g7h8-i9j0-1234-efgh-ij5678901234",
            "text": "Strength training can increase muscle mass and improve bone density, especially important as we age.",
        },
    ]

    # Rerank the results
    results = rerank_results(query, chunks)

    # Print the reranked results
    print("Reranked results:")
    for label in results.labels:
        print(f"Chunk {label.chunk_id} (Relevancy: {label.relevancy}):")
        print(
            f"Text: {next(chunk['text'] for chunk in chunks if chunk['id'] == label.chunk_id)}"
        )
        print(f"Reasoning: {label.reason}")
        print()


if __name__ == "__main__":
    main()
