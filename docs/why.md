---
title: Why use Instructor?
description: Turn model output into typed Python records, validate them and decide when to retry.
---

# Why use Instructor?

Use Instructor when your next step depends on the shape or validity of a
model's answer. A valid JSON object can still be missing a name or contain
an impossible age. You can state those rules in a Pydantic model and use it
for both the provider request and local validation.

## Extract a typed record

[Install the OpenAI extra](installation.md) and set `OPENAI_API_KEY` to
run this example.

```python
import instructor
from pydantic import BaseModel, Field


class User(BaseModel):
    name: str
    age: int | None = Field(default=None, ge=0)


client = instructor.from_provider("openai/gpt-6-luna")
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "My name is Priya and I'm 31."}],
    max_retries=2,
)

print(user.name, user.age)
```

Your editor knows the return type is `User`. An omitted age becomes
`None`. A negative age fails validation. Instructor can send the error
back to the model and try again. With `max_retries=2` on this call,
there can be up to three extraction attempts. The SDK has its own
[transport retry policy](concepts/retrying.md).

To use Claude or Gemini, choose the [corresponding SDK and model](integrations/model-selection.md).
The response model and `create()` call stay the same.

## Choose what to validate

- Use [nested models and collections](concepts/models.md) for a record with
  several addresses or an invoice with multiple line items.
- Use [validators](concepts/validation.md) to check a value against the
  source text or enforce an application rule.
- Use [iterable streaming](concepts/iterable.md) to process completed
  records as they arrive. [Partial streaming](concepts/partial.md) can
  show provisional values while a record is still being generated.

Schema validation alone cannot establish that an answer is true. A plausible
age can satisfy the schema even if the source never supplied it. Validate
against your source when that distinction matters. If your application
only displays free-form text, a native SDK call may be sufficient.

[Get started](getting-started.md){ .md-button .md-button--primary }
