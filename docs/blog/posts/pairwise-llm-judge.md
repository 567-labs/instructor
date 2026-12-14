---
authors:
  - jxnl
categories:
  - LLM
  - Pydantic
comments: true
date: 2024-10-17
description: Ask whether a passage supports an answer and check the returned evidence locally.
draft: false
tags:
  - LLM
  - Pydantic
  - Instructor
  - Text Relevance
  - AI Evaluation
---

# Building a Pairwise LLM Judge with Instructor and Pydantic

Does a retrieved passage answer the question? Ask for a short piece
of supporting evidence and let your code verify that the words appear
in the passage. If the model finds no supporting text, it can return
`null`.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Setting up the environment

Install `instructor[openai,templates]` and set `OPENAI_API_KEY`.

## Creating the judge function

```python
import instructor
from pydantic import BaseModel, ValidationInfo, field_validator


class Judgment(BaseModel):
    quote: str | None

    @field_validator("quote")
    @classmethod
    def check_quote(cls, quote: str | None, info: ValidationInfo) -> str | None:
        text = (info.context or {}).get("text", "")
        if quote is not None and (not quote.strip() or quote not in text):
            raise ValueError("Copy the supporting text verbatim or return null")
        return quote


client = instructor.from_provider("openai/gpt-6-luna")


def judge(question: str, text: str) -> Judgment:
    return client.create(
        response_model=Judgment,
        messages=[
            {
                "role": "system",
                "content": "Quote the answer exactly. Return null if none is present.",
            },
            {"role": "user", "content": "Question: {{ question }}\nText: {{ text }}"},
        ],
        context={"question": question, "text": text},
    )


print(judge("When does the library close?", "The library closes at 18:00.").quote)
```

## Testing the judge

A quote can occur in the passage yet refer to a different subject.
Include irrelevant passages and questions with no answer in your
test set. Compare the decisions with human labels. To order several
passages by relevance, see [reranking](llm-as-reranker.md).
