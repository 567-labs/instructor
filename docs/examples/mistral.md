---
title: Extract a typed record with Mistral
description: Use the Mistral SDK and Instructor's default tool mode.
---

# Structured outputs using Mistral

Install `instructor[mistral]` and set `MISTRAL_API_KEY` for your
Mistral account. Use a model available to that account.

```python
import instructor
from pydantic import BaseModel


class UserDetails(BaseModel):
    name: str
    age: int


client = instructor.from_provider("mistral/mistral-small-latest")
person = client.create(
    response_model=UserDetails,
    messages=[{"role": "user", "content": "Jason is 25."}],
)
print(person)
```

The `mistral/` prefix selects the native Mistral SDK. To use an existing
SDK client or choose another output mode, see the
[Mistral guide](../integrations/mistral.md).
