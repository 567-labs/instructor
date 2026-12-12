---
title: Observe requests, retries and usage
description: Register client-wide or per-request hooks to monitor Instructor attempts without logging private payloads.
---

# Hooks

Hooks are synchronous callbacks on events in the shared extraction loop.
Use them to count Instructor attempts, observe validation failures or
capture provider usage.

## Hook Events

| Event | When it fires | Handler input |
| --- | --- | --- |
| `completion:kwargs` | Before an SDK call | Prepared request keyword arguments |
| `completion:response` | When the SDK returns | Raw response |
| `completion:usage` | After compatible usage is recorded | Cumulative usage and `attempt_number` |
| `completion:error` | When a call fails before returning a response | Exception and retry metadata |
| `parse:error` | When parsing or model validation fails | Exception and retry metadata |
| `completion:last_attempt` | When retries are exhausted or a budget stops them | Exception and retry metadata |

A response-cache hit skips these events. A single SDK call may make
several HTTP requests internally. See [attempt counts](retrying.md).
[Decisions](decisions.md) and [native single-schema xAI requests](../integrations/xai.md)
use separate execution paths.

## Registering and Removing Hooks

Use `client.on(...)` to listen across calls. For one extraction, pass a
`Hooks` instance on the call. Its callbacks run alongside client
callbacks. This example logs only the attempt number and error type.

```python
import instructor
from instructor.core import Hooks
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


def record_failure(error: Exception, *, attempt_number: int) -> None:
    print(f"Attempt {attempt_number} failed with {type(error).__name__}")


client = instructor.from_provider("openai/gpt-6-luna")
client.on("parse:error", record_failure)

request_hooks = Hooks()
request_hooks.on("completion:error", record_failure)
user = client.create(
    messages=[{"role": "user", "content": "John is 30 years old."}],
    response_model=User,
    hooks=request_hooks,
)

client.off("parse:error", record_failure)
```

- Use an event string or an `instructor.core.HookName` enum member.
- `client.off(event, handler)` removes one registration.
  `client.clear(event)` removes all handlers for that event.
  `client.clear()` removes all client handlers.
- Combine hook sets with `first + second` or `Hooks.combine(first, second)`.

## Retry Metadata

Error callbacks can accept any of these keyword arguments.

- `attempt_number` counts from 1.
- `max_attempts` includes the first attempt. It is `None` with a custom
  Tenacity policy.
- `is_last_attempt` is true if the loop has already decided to stop.
  A custom policy can stop later, so use `completion:last_attempt`
  to observe exhaustion.

A handler that accepts only the exception still works. Terminal
interruptions and cancellation can propagate without a last-attempt
event. Catch [errors](error_handling.md) at the call site and around
stream iteration.

## Cumulative Usage

`completion:usage` fires while all observed responses have compatible
usage metadata. Each listener gets a separate copy. **Keep the latest
snapshot** for one extraction. Summing snapshots counts retries twice.

```python
from instructor.core import Hooks


def record_usage(usage, *, attempt_number: int) -> None:
    print(attempt_number, usage.total_tokens)


hooks = Hooks()
hooks.on("completion:usage", record_usage)
```

Pass `hooks=hooks` to an OpenAI call. The same event also supports
native Groq and Anthropic Messages. Anthropic reports separate input
and output counts. See [usage by provider](usage.md#retry-totals-and-provider-differences).
Streaming may end without final usage.

To see the original usage per attempt, copy it in `completion:response`
before Instructor adds earlier attempts. That hook receives the actual
response. Changing it can affect validation and invalidate token budgets.

## Testing with Hooks

Event handlers can run against [offline SDK transports](../contributing.md)
or a saved response. Count HTTP requests at the transport to verify retry
or cache behavior. Avoid logging full requests, responses or validation
errors, which can include private text. See [logging](logging.md).
