---
authors:
  - ivanleomk
categories:
  - Gemini
  - Document Processing
comments: true
date: 2024-11-11
description: Summarize a PDF locally loaded into a Gemini request and validate the shape of the response.
draft: false
slug: pdf-processing-with-structured-outputs-with-gemini
tags:
  - Gemini
  - Document Processing
  - PDF Analysis
  - Pydantic
  - Python
---

# Summarize a PDF with Gemini

For a short PDF, you can send it inline with your question and ask
Gemini to return a structured summary. The model sees the document,
so choose a file you have permission to share.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Quick setup

Install `instructor[google-genai]`, set `GOOGLE_API_KEY` and put a file
named `paper.pdf` in your working directory.

```python
import instructor
from pydantic import BaseModel


class Summary(BaseModel):
    main_finding: str
    limitation: str


client = instructor.from_provider("google/gemini-3.8-flash")
result = client.create(
    response_model=Summary,
    messages=[
        {
            "role": "user",
            "content": [
                "Summarize the main finding and one limitation of this paper.",
                instructor.PDF.from_path("paper.pdf"),
            ],
        }
    ],
)
print(result)
```

The response model checks that both fields exist. Review the original
document to verify the claims, or request [source quotes](../../examples/exact_citations.md).

For larger files or repeated questions, check the
[Google Gen AI file examples](../../integrations/genai.md).
Reusing an uploaded file can reduce the bytes sent with each request.
