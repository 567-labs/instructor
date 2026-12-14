---
title: Provider prompt caching
description: Reuse a long input across different questions and check the provider's cache usage.
---

# Prompt Caching

Prompt caching lets a provider reuse part of an earlier input while
generating a fresh response. Each call still reaches the provider. To
reuse an entire validated answer locally, use [response caching](caching.md).

Put stable instructions and reference text first. Put the changing question
last. A new model, tool schema or early message can change the shared prefix.

## Prompt Caching in OpenAI

On eligible models, OpenAI can reuse matching input prefixes automatically.
For Chat Completions, look for `usage.prompt_tokens_details.cached_tokens`.
For Responses, the native field is `usage.input_tokens_details.cached_tokens`.
These counts are included in the input total. See
[OpenAI's prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching)
for model minimums, retention and pricing.

## Prompt Caching in Anthropic

Use an explicit `cache_control` breakpoint after a long, stable block.
This example sends one request whenever you call `answer(document, question)`.
Install `instructor[anthropic]` and set `ANTHROPIC_API_KEY`.

```python
import instructor
from pydantic import BaseModel


class Answer(BaseModel):
    answer: str


client = instructor.from_provider("anthropic/claude-haiku-5-5", max_retries=0)


def answer(document: str, question: str) -> Answer:
    result, completion = client.create_with_completion(
        response_model=Answer,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": document,
                        "cache_control": {"type": "ephemeral"},
                    },
                    {"type": "text", "text": question},
                ],
            }
        ],
        max_retries=0,
    )
    usage = completion.usage
    print(usage.cache_creation_input_tokens, usage.cache_read_input_tokens)
    return result
```

To check reuse, ask a second question about the same document. A positive
`cache_creation_input_tokens` count records a write. A positive
`cache_read_input_tokens` count records reuse. A short document may be
below the [model's minimum](https://platform.claude.com/docs/en/models/haiku-5-5/overview).
Cached entries can also expire.

Anthropic reports these counts separately from uncached `input_tokens`.
If validation retries are enabled, the completion can include tokens from
multiple attempts. See [usage accounting](usage.md) and the
[Anthropic integration](../integrations/anthropic.md).
