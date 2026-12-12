---
title: Bound retries and request costs
description: Count validation attempts and SDK requests, limit token use, and set timeouts or a Tenacity policy.
---

# Bound retries and request costs

A validation retry asks the model to correct an answer. A transport retry
resends an HTTP request after an error. For OpenAI and Anthropic, set
`max_retries=0` on **both** the factory and the call to disable both.

## Count SDK Requests Separately from Extraction Attempts

| Where you set `max_retries` | What it limits | Default |
| --- | --- | --- |
| `OpenAI(...)`, `Anthropic(...)` or `from_provider(...)` using these SDKs | Extra HTTP requests per SDK call after eligible failures | SDK default, usually 2 |
| `client.create(...)` or `client.create_with_completion(...)` on a shared Instructor client | Additional validation attempts | 3 |
| A callable wrapped directly with `instructor.patch(...)` | Additional validation attempts | 1 |

Sync and async clients follow the same counting rules. With an integer limit,
a successful first answer ends the loop. A negative validation retry count
acts like zero. Eligible failures include invalid JSON, an unexpected
response shape and Pydantic validation errors. An exhausted SDK rate-limit,
connection or server error normally ends the extraction with
`InstructorRetryException`.

Suppose both limits are two. A sequence of `429 → invalid answer → 500 →
valid answer` takes four HTTP requests and two Instructor attempts. A
persistent `429` takes three HTTP requests and one Instructor attempt.
Multiplying the two *attempt* limits gives an upper bound for these SDKs.
Measure HTTP requests at the transport to find the actual count.

OpenAI-compatible endpoints and Azure use the OpenAI SDK retry settings.
Check the [OpenAI](https://github.com/openai/openai-python#retries) and
[Anthropic](https://platform.claude.com/docs/en/cli-sdks-libraries/sdks/python)
SDK guides for eligible errors. Other SDKs can have different transport
policies. [Decisions](decisions.md) and [native single-schema xAI
requests](../integrations/xai.md) bypass Instructor's validation retry loop.

## Instructor's Built-in Retries

Allow one correction and keep the SDK to one HTTP attempt per call.

```python
import instructor
from pydantic import BaseModel, Field


class User(BaseModel):
    name: str
    age: int = Field(ge=0)


client = instructor.from_provider("openai/gpt-6-luna", max_retries=0)
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "John is 30 years old."}],
    max_retries=1,
    validation_feedback="compact",
)
```

[Compact feedback](reask_validation.md#shorter-corrections) shortens the
correction after a failure. The default `"full"` includes details that
can be useful for custom validators. Neither setting changes the number
of retries allowed.

## Limit Validation Retry Cost

Pass a positive integer `token_budget` on the extraction call. Instructor
checks [cumulative token usage](usage.md#retry-totals-and-provider-differences)
after a failed validation, before preparing a correction.

```python
import instructor
from instructor.core import TokenBudgetExceeded, TokenUsageUnavailableError
from pydantic import BaseModel, Field


class Count(BaseModel):
    value: int = Field(ge=0)


client = instructor.from_provider("openai/gpt-6-luna")
try:
    count = client.create(
        response_model=Count,
        messages=[{"role": "user", "content": "Count the items: apple, pear."}],
        max_retries=2,
        token_budget=2_000,
    )
except TokenBudgetExceeded as error:
    print(error.total_usage)
except TokenUsageUnavailableError:
    print("Could not verify usage for another attempt.")
```

- Usage at or above the limit stops a retry. A **successful** answer is
  returned even if the request crossed the budget.
- Missing, negative or contradictory counts can prevent another attempt.
  Budgets require compatible usage metadata and a structured, non-streaming
  response. Native xAI does not support token budgets.
- The budget cannot interrupt a request, limit its output or account for
  unreported usage. Set the provider's output-token limit separately.

## Provider Stops

A refusal, content block or explicit interruption raises
`IncompleteOutputException` even if the payload looks valid. These signals
include a Google prompt block, an Anthropic `pause_turn` and an xAI time
limit. Instructor does not send an automatic validation retry. Inspect
`error.last_completion` for the provider's reason.

On a token or context limit, an iterable can yield complete records before
raising. A partial stream keeps the latest snapshot. Check that the stream
ended normally before treating its results as complete.

## Timeouts and Whole-Operation Deadlines

On the shared retry path, a numeric `timeout` on `create()` is forwarded
to the SDK. With integer retries, elapsed time also limits further attempts.
Instructor checks that limit after a failure. An in-flight request, SDK
backoff, parsing or validation can continue past it. A successful response
can still arrive after the limit.

A timeout object or an SDK-level timeout alone does not set Instructor's
elapsed-time limit. With a custom Tenacity policy, specify its stop
condition. `stop_after_delay` also checks between attempts.

For an async operation, the application can cancel after a deadline.

```python
import asyncio

import instructor
from openai import AsyncOpenAI
from pydantic import BaseModel


class Answer(BaseModel):
    value: int


async def extract():
    async with AsyncOpenAI(max_retries=0, timeout=2.0) as sdk:
        client = instructor.from_openai(sdk, model="gpt-6-luna")
        return await asyncio.wait_for(
            client.create(
                response_model=Answer,
                messages=[{"role": "user", "content": "Extract seven."}],
                max_retries=1,
            ),
            timeout=5.0,
        )
```

`asyncio.wait_for` waits for cancellation cleanup, and synchronous validators
can block the event loop. The remote provider can keep working. Cancelling a
thread that runs a synchronous client also leaves its HTTP request running.
For lazy streams, include iteration and cleanup in the deadline.

## Error-Specific Retries

Pass a Tenacity `Retrying` or `AsyncRetrying` instance to control which
errors trigger a retry, how long to wait and when to stop. This policy sees
original SDK and validation errors. It replaces the integer retry policy.
Tenacity's `stop_after_attempt(3)` includes the first attempt.

```python
import instructor
from openai import APIConnectionError, InternalServerError, RateLimitError
from pydantic import BaseModel, ValidationError
from tenacity import (
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6-luna", max_retries=0)
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "John is 30 years old."}],
    max_retries=Retrying(
        retry=retry_if_exception_type(
            (APIConnectionError, InternalServerError, RateLimitError, ValidationError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_random_exponential(max=10),
    ),
)
```

Pick SDK exception classes for your provider. This example retries only the
listed exception types. Instructor propagates budget stops, incomplete
output and cancellation even under a custom policy.

## Logging and Monitoring

An outer `@retry` decorator observes the whole extraction. Each restart
gets a new budget and can repeat every inner attempt. Use [hooks](hooks.md)
to monitor validation attempts without restarting the function.

- `completion:kwargs` fires before an SDK call and `completion:response`
  after a response. SDK-internal retries do not produce extra hooks.
- `parse:error` reports a validation or parsing failure. With custom
  policies, `max_attempts` is unknown and `is_last_attempt=False` can
  mean the stop condition has yet to run.
- `completion:last_attempt` reports exhaustion. Cancellation propagates
  without an error or last-attempt hook.

For [failed requests](error_handling.md#retry-exhausted), `n_attempts`
counts Instructor attempts and `failed_attempts` records parsing failures.
Measure elapsed time around the entire operation for end-to-end latency.
