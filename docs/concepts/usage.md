---
title: Track token usage across retries
description: Read token usage from the same request as the structured result, including failed validation attempts.
---

# Track token usage across retries

Call [`create_with_completion()`](raw_response.md) to get the validated
answer and provider metadata in one request. A [provider
stop](retrying.md#provider-stops) can occur before any usage is available.

```python
import instructor
from instructor.core import IncompleteOutputException
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6-luna")
try:
    user, completion = client.create_with_completion(
        response_model=User,
        messages=[{"role": "user", "content": "Jason is 25 years old."}],
    )
except IncompleteOutputException as error:
    print(getattr(error.last_completion, "usage", None))
    raise

print(completion.usage)
```

## Retry totals and provider differences

For compatible structured responses, Instructor accumulates usage over
validation attempts and updates the latest `completion.usage` in place.
Successful Pydantic models and `ListResponse` objects also expose
`_total_usage` when all observed responses have compatible metadata.
**Do not sum successive cumulative records.**

| API | How to read usage |
| --- | --- |
| OpenAI Chat Completions | `prompt_tokens` and `completion_tokens` are included in `total_tokens`. Cached and reasoning tokens are breakdowns of these counts. |
| OpenAI Responses | The raw object keeps `input_tokens` and `output_tokens`. Instructor maps them to `prompt_tokens` and `completion_tokens` in `_total_usage`, including available cache and reasoning details. |
| Anthropic Messages, standard and beta | Add `cache_read_input_tokens` and `cache_creation_input_tokens` to uncached `input_tokens` to count all input tokens. |
| Native Groq | Instructor accumulates the SDK's Chat Completions counters. |
| OpenRouter | The prompt and completion amounts in `cost_details` are components of the upstream inference cost. Instructor accumulates each reported amount separately. |
| Google GenAI | Inspect `usage_metadata` on the raw response. |
| Other SDKs | Check the raw response. A cumulative total may be unavailable. |

Missing counts are **unknown**. An accumulator can carry forward a
subtotal or fill an absent optional field with zero. Parsed streams
do not provide a final cumulative record. An interrupted stream may
never receive final usage.

A [response-cache hit](caching.md) can return historical usage without
another extraction request. [Prompt caching](prompt_caching.md) still
sends a request. Pricing depends on the provider and token category.

## Observe attempts

Use a [`completion:usage` hook](hooks.md#cumulative-usage) for a copied
cumulative snapshot. For individual responses, copy usage inside a
`completion:response` hook before Instructor adds earlier attempts.
Pass a fresh hook set on one call to keep concurrent records separate.

```python
from copy import deepcopy

from instructor.core import Hooks

attempt_usage = []
hooks = Hooks()


def record_attempt(response):
    attempt_usage.append(deepcopy(getattr(response, "usage", None)))


hooks.on("completion:response", record_attempt)
```

Pass `hooks=hooks` to a non-streaming request that reports `usage`.
This captures responses visible to Instructor. SDK transport retries
and separate calls from [LLM validators](semantic_validation.md) can
add work outside the extraction loop.

A [token budget](retrying.md#limit-validation-retry-cost) can prevent
another validation attempt. A response hook that changes the reported
token charge makes it unverifiable. After a failed budgeted extraction,
Instructor then raises `TokenUsageUnavailableError`.

For [batch jobs](batch.md), each `BatchSuccess.usage` contains that
row's usage dictionary or `None`. This attribute is excluded from
`model_dump()` to preserve the batch result format.
