---
title: Track token usage across retries
description: Read token usage for Chat Completions, Responses and Messages, including the cost of failed validation attempts.
---

# Track token usage across retries

With [`create_with_completion`](raw_response.md), the second return value
contains the SDK's usage when available. An interrupted request can
raise [`IncompleteOutputException`](retrying.md#provider-stops) before
the provider reports any usage. Treat missing counts as unknown.

```python
import instructor
from pydantic import BaseModel

from instructor.core import IncompleteOutputException


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6-luna")
try:
    user, completion = client.create_with_completion(
        response_model=User,
        messages=[
            {"role": "user", "content": "Extract the user. Jason is 25 years old."}
        ],
    )
except IncompleteOutputException as exc:
    print(getattr(exc.last_completion, "usage", None))
    raise

print(completion.usage)
```

## Retry totals and provider differences

Set a [retry token budget](retrying.md#limit-validation-retry-cost) to stop another
validation attempt when cumulative usage reaches a limit. Missing or
contradictory counts cannot authorize another budgeted attempt. A valid
answer can still cross the budget on the last request.

For structured responses from OpenAI Chat Completions, native Groq and
standard or beta Anthropic Messages, Instructor adds usage across validation
retries and updates `completion.usage` in place. This value includes earlier
attempts. Do not sum usage from multiple retained retry
completions. Successful Pydantic models and `ListResponse` results also expose
`_total_usage` when all observed responses have compatible usage metadata.

This accounting is not available for every SDK or API. OpenAI Responses uses a
different usage type. For the non-streaming Responses API, Instructor now
projects `ResponseUsage` onto the shared Chat Completions shape so that input,
output, and total tokens accumulate across retries, with `cached_tokens` and
`reasoning_tokens` echoed back when present. Other native provider SDKs
may expose raw usage without a cumulative `_total_usage`. An absent
optional field does not establish zero consumption. Current
accumulation can fill some absent fields with zero or carry forward a known
subtotal. Streaming parsed results do not provide a final cumulative usage
record, and an interrupted stream may never receive final usage.

Token categories have different relationships across providers. OpenAI cached
prompt tokens and reasoning completion tokens are breakdowns of the enclosing
totals. Anthropic cache-read and cache-creation input tokens must be added to
its uncached `input_tokens` to get inclusive input. Do not sum every numeric
usage field or derive a bill from total tokens alone.

For OpenRouter, `cost_details` adds reported upstream inference, prompt and
completion costs independently. The prompt and completion amounts are
components of the inference cost. Other entries carry the latest metadata.

Each `BatchSuccess.usage` contains that row's provider usage dictionary or
`None` if unavailable. The attribute is excluded from `model_dump()` to
preserve the existing batch result format.

Use [`completion:usage`](hooks.md#cumulative-usage) for copied cumulative
snapshots. Replace the previous snapshot instead of summing these events.
To preserve per-attempt provider metadata, copy it immediately inside a
`completion:response` hook, before Instructor updates the response.

```python
from copy import deepcopy

attempt_usage = []


def record_attempt(response):
    attempt_usage.append(deepcopy(getattr(response, "usage", None)))


client.on("completion:response", record_attempt)
```

A response hook that changes the reported token charge makes that charge
unverifiable. With a token budget, a failed extraction then raises
`TokenUsageUnavailableError` before another request can be sent.

This example applies to non-streaming responses with a `usage` attribute.
Google responses use `usage_metadata`, and native xAI follows a separate path.
A local response-cache hit can restore historical completion usage without a
new provider request. It is different from provider prompt caching.
