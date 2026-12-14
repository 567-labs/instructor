---
authors:
  - ivanleomk
categories:
  - Gemini
  - Document Processing
comments: true
date: 2024-11-15
description: Check Gemini citations against the text of the named PDF pages.
slug: eliminating-hallucinations-with-structured-outputs-using-gemini
draft: false
tags:
  - Gemini
  - Document Processing
  - PDF Analysis
  - Pydantic
  - Python
---

# Verify citations from a PDF with Gemini

A page number makes a claim easier to review. A quote lets your
application check that the cited words appear on that page.
You still need to decide whether those words support the answer.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Setting up the environment

Install `instructor[google-genai,templates]` and `pymupdf`, then set
`GOOGLE_API_KEY`. Start with a short, text-based PDF you have
permission to share. For a scanned page, run optical character
recognition first.

## Processing the PDF

Number the pages starting at one. Use the same extracted text in
the prompt and as local validation context. Return an empty list
when no claim can be supported.

```python
import instructor
import pymupdf
from pydantic import BaseModel, ValidationInfo, model_validator


class Claim(BaseModel):
    answer: str
    quote: str
    page_number: int

    @model_validator(mode="after")
    def check_source(self, info: ValidationInfo) -> "Claim":
        pages = (info.context or {}).get("pages", {})
        page = pages.get(self.page_number, "")
        if not self.quote.strip() or self.quote not in page:
            raise ValueError("Copy the exact words from the cited page")
        return self


class Findings(BaseModel):
    claims: list[Claim]


def ask(path: str, question: str) -> Findings:
    with pymupdf.open(path) as document:
        pages = {i: page.get_text() for i, page in enumerate(document, start=1)}
    if not any(text.strip() for text in pages.values()):
        raise ValueError("The PDF has no searchable text")
    source = "\n".join(f"Page {i}\n{text}" for i, text in pages.items())
    client = instructor.from_provider("google/gemini-3.8-flash")
    return client.create(
        response_model=Findings,
        context={"pages": pages, "source": source, "question": question},
        messages=[
            {
                "role": "system",
                "content": (
                    "For each claim, cite one page number and an exact quote. "
                    "Return no claims when the source has no answer."
                ),
            },
            {"role": "user", "content": "{{ source }}\nQuestion: {{ question }}"},
        ],
    )


if __name__ == "__main__":
    result = ask("report.pdf", "What changed in the reporting period?")
    for claim in result.claims:
        print(claim.page_number, claim.quote, claim.answer)
```

The check is case-sensitive and includes whitespace. PDF line breaks
can make an otherwise plausible quote fail. If you normalize the
source, apply the same transformation during validation.

## Highlighting citations in the PDF

PyMuPDF indexes pages from zero. For a validated claim, select
`document[claim.page_number - 1]` and use
`page.search_for(claim.quote)` to locate the text. Review repeated
matches before adding a highlight. Save annotations to a new file
to preserve the source.

![Example of a highlighted quotation in a financial report](./img/gemini_citations.png)

For a PDF whose layout matters, see
[sending a PDF to Gemini](chat-with-your-pdf-with-gemini.md).
For approximate text matching, see
[answering with source quotes](../../examples/exact_citations.md).
