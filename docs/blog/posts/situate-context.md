---
authors:
  - jxnl
categories:
  - Anthropic
  - LLM Techniques
  - Python
comments: true
date: 2024-09-26
description:
  Learn to implement Anthropic's Contextual Retrieval with async processing
  to enhance RAG systems and preserve crucial context efficiently.
draft: false
tags:
  - Contextual Retrieval
  - Async Processing
  - RAG Systems
  - Performance Optimization
  - Document Chunking
---

# Implementing Anthropic's Contextual Retrieval with Async Processing

Anthropic's [Contextual Retrieval](https://www.anthropic.com/engineering/contextual-retrieval) technique enhances RAG systems by preserving crucial context.

This post examines the method and demonstrates an efficient implementation using async processing. We'll explore how to optimize your RAG applications with this approach, building on concepts from our [async processing guide](./learn-async.md).

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Background: The Context Problem in RAG

Anthropic identifies a key issue in traditional RAG systems: loss of context when documents are split into chunks. They provide an example:

"Imagine you had a collection of financial information (say, U.S. SEC filings) embedded in your knowledge base, and you received the following question: 'What was the revenue growth for ACME Corp in Q2 2023?'

A relevant chunk might contain the text: 'The company's revenue grew by 3% over the previous quarter.' However, this chunk on its own doesn't specify which company it's referring to or the relevant time period."

## Anthropic's Solution: Contextual Retrieval

Contextual Retrieval solves this by adding chunk-specific explanatory context before embedding. Anthropic's example:

```
original_chunk = "The company's revenue grew by 3% over the previous quarter."

contextualized_chunk = "This chunk is from an SEC filing on ACME corp's performance in Q2 2023; the previous quarter's revenue was $314 million. The company's revenue grew by 3% over the previous quarter."
```

## Implementing Contextual Retrieval

Anthropic uses Claude to generate context. They provide this prompt:

```
<document>
{{WHOLE_DOCUMENT}}
</document>
Here is the chunk we want to situate within the whole document
<chunk>
{{CHUNK_CONTENT}}
</chunk>
Please give a short succinct context to situate this chunk within the overall document for the purposes of improving search retrieval of the chunk. Answer only with the succinct context and nothing else.
```

## Performance Improvements

Anthropic reports significant improvements:

- Contextual Embeddings reduced top-20-chunk retrieval failure rate by 35% (5.7% → 3.7%).
- Combining Contextual Embeddings and Contextual BM25 reduced failure rate by 49% (5.7% → 2.9%).
- Adding reranking further reduced failure rate by 67% (5.7% → 1.9%).

## Instructor implementation of Contextual Retrieval with Async Processing

Use Python 3.11 or later. Install `instructor[anthropic]` and set `ANTHROPIC_API_KEY`. The
example sends the same source document with each chunk. Each request
uses the standard Messages API and marks the document as a cacheable
prefix. Check the [prompt caching requirements](anthropic-prompt-caching.md)
for your model. The short sample below may be too small to cache.

```python
import asyncio

import instructor
from anthropic import AsyncAnthropic
from pydantic import BaseModel


class SituatedContext(BaseModel):
    title: str
    context: str


async def process(doc: str, chunks: list[str]) -> list[SituatedContext]:
    async with AsyncAnthropic() as sdk:
        client = instructor.from_anthropic(sdk, model="claude-haiku-5-5")

        async def explain(chunk: str) -> SituatedContext:
            return await client.create(
                response_model=SituatedContext,
                max_tokens=1024,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": doc,
                                "cache_control": {"type": "ephemeral"},
                            },
                            {
                                "type": "text",
                                "text": (
                                    "Give the document title and one sentence that "
                                    "places this excerpt in context. " + chunk
                                ),
                            },
                        ],
                    }
                ],
            )

        results = []
        for i in range(0, len(chunks), 4):
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(explain(c)) for c in chunks[i : i + 4]]
            results.extend(task.result() for task in tasks)
        return results


if __name__ == "__main__":
    chunks = ["Revenue rose 3%.", "Exports fell 1%."]
    doc = "ACME quarterly report, April 2025. " + " ".join(chunks)
    for chunk, result in zip(chunks, asyncio.run(process(doc, chunks))):
        print(result.context, chunk)
```

## Considerations from Anthropic's article

Choose chunk boundaries that preserve useful context, and measure retrieval
quality on questions from your application. This example keeps the full
document before each excerpt and runs up to four calls at a time.
Concurrent requests may arrive before the first cache entry is written.

Keep the generated context separate from the original text so citations
can refer back to the source. See [document segmentation](../../examples/document_segmentation.md)
for a way to split text by topic while preserving the original lines.
