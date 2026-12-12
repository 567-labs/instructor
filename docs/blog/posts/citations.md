---
authors:
- jxnl
categories:
- Pydantic
comments: true
date: 2023-11-18
description: Verify citations against a source before considering model-based review.
draft: false
slug: validate-citations
tags:
- Pydantic
- LLM
- Data Accuracy
- Citation Verification
- Python
---

# Verifying LLM citations with Pydantic

An extracted quote can be genuine and still fail to support a
claim. Check for the quote locally first. Review whether it supports
the answer separately.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Check the text

For exact matches, reject blank quotes and check that each quote is
a substring of the cited passage. Pass that passage through validation
context so the check can run without a second provider call.

```python
from pydantic import BaseModel, ValidationInfo, field_validator


class Statement(BaseModel):
    claim: str
    quote: str

    @field_validator("quote")
    @classmethod
    def check_source(cls, value: str, info: ValidationInfo) -> str:
        source = (info.context or {}).get("source", "")
        if not value.strip() or value not in source:
            raise ValueError("Quote the source exactly")
        return value


Statement.model_validate(
    {"claim": "Mina studied physics.", "quote": "studied physics"},
    context={"source": "Mina studied physics at Waterloo."},
)
```

The same validator works with `client.create(response_model=Statement, ...)`
when you pass the source in both the prompt and the validation context.
For approximate matches, see the
[extraction example](../../examples/exact_citations.md).

## Check the interpretation

The words `studied physics` also occur in `Mina never studied physics`.
Include enough context when presenting a quote for review. In a long
document, [validate the page number](generating-pdf-citations.md) too.

If you use a model to review the claim, budget for an additional request
and evaluate the review against human judgments. Consider reviewing a
sample offline. A validator that makes its own model call can run
again on [validation retries](../../concepts/retrying.md).

See [pairwise relevance judgments](pairwise-llm-judge.md) and
[chain-of-density summaries](chain-of-density.md).
