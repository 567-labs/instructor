---
title: Instructor's design principles
description: Keep domain types and business rules in Python while Instructor handles provider request formats and validation.
---

# Philosophy

Use the same Python type to describe what you want from the model and
to check the answer. Keep decisions about what to do with that answer
in your application.

## Start with what developers know

Suppose a support desk needs the customer's name, product and issue.
Ask for the three fields in one call. A local function can format the
result without another request.

```python
import instructor
from pydantic import BaseModel


class Ticket(BaseModel):
    customer: str
    product: str
    issue: str


def subject(ticket: Ticket) -> str:
    return f"{ticket.product} / {ticket.issue}"


client = instructor.from_provider("openai/gpt-6-luna")
ticket = client.create(
    response_model=Ticket,
    messages=[{"role": "user", "content": "Mina says Calendar hides past meetings."}],
)
print(subject(ticket))
```

You can test `subject` with a `Ticket` constructed in Python. Add
[field constraints](validation.md) for rules that must hold. A value
can satisfy those constraints and still be factually wrong. For claims
that need evidence, [check them against the source](reask_validation.md).

## Keep the provider visible

You choose the [provider and model](from_provider.md). Instructor
translates the response schema and validates the answer. Each SDK
still has its own credentials, capabilities and transport limits.

- [Wrap an SDK client](patching.md) when you need control of its
  configuration or lifetime.
- Use [`create_with_completion()`](raw_response.md) to get the raw
  provider response alongside the validated result in the same call.
- Pass `response_model=None` to an ordinary `client.create()` to
  skip structured extraction. You can also use your SDK client directly.
- Set [retry limits](retrying.md) and observe [usage](usage.md) to
  see what happens when validation fails.

## Composition beats configuration

Group related [fields and types](types.md) into one response model.
Use a [list](lists.md) when several records come from the same
source. Choose [batch processing](batch.md) for independent inputs.
Keep actions such as sending a message or approving a payment behind
your own authorization checks, even when a tool call validates.

For implementation details, follow a [request through the adapters](../architecture.md).
