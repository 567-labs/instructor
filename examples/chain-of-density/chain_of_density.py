"""Produce successive summaries with a minimum density of named entities."""

from functools import lru_cache

from openai import OpenAI
from pydantic import BaseModel, Field, field_validator

import instructor


@lru_cache(maxsize=1)
def english():
    import spacy

    return spacy.load("en_core_web_sm")


class InitialSummary(BaseModel):
    summary: str


class RewrittenSummary(InitialSummary):
    missing: list[str] = Field(
        min_length=1, max_length=3, description="Entities added to this draft"
    )

    @field_validator("summary")
    @classmethod
    def check_density(cls, summary: str) -> str:
        doc = english()(summary)
        if len(doc) < 60 or len(doc.ents) < 0.08 * len(doc):
            raise ValueError(
                "Aim for 80 words with at least eight named entities per 100 tokens"
            )
        return summary


def summarize_article(article: str, summary_steps: int = 3) -> list[str]:
    with OpenAI() as sdk:
        client = instructor.from_openai(sdk, model="gpt-6-luna")
        initial = client.create(
            InitialSummary,
            [
                {
                    "role": "system",
                    "content": "Summarize the article in about 80 words.",
                },
                {"role": "user", "content": article},
            ],
        )
        summaries = [initial.summary]
        for _ in range(summary_steps):
            revision = client.create(
                RewrittenSummary,
                [
                    {
                        "role": "system",
                        "content": "Add 1–3 entities from the article to the previous summary. "
                        "Keep existing details and stay close to 80 words.",
                    },
                    {"role": "user", "content": article},
                    {"role": "user", "content": summaries[-1]},
                ],
            )
            summaries.append(revision.summary)
        return summaries
