---
title: Writing a provider guide
description: Use the public client, generated mode reference and offline tests to document a provider.
---

# Writing a provider guide

Use the provider's name as the page title. Start with the short installation
command for its [extra](../installation.md), the required credential names
and a current model ID. Never put a real key in an example.

## Basic example

In a provider-specific guide, replace `os.environ["INSTRUCTOR_MODEL"]` with
a [registered prefix](../concepts/from_provider.md#supported-providers)
and a model ID. Prefixes are case-sensitive. Preserve any further slashes
in the ID. If the service has no prefix, show the supported SDK or
[custom endpoint](../integrations/openai-compatible-gateways.md) setup. Leave the mode unset to exercise
the provider default. If a reader needs a custom SDK client, show the
provider's dedicated factory separately.

```python
import os

import instructor
from pydantic import BaseModel


class Person(BaseModel):
    name: str
    age: int


client = instructor.from_provider(os.environ["INSTRUCTOR_MODEL"])
person = client.create(
    response_model=Person,
    messages=[{"role": "user", "content": "Mina is 32 years old."}],
)
print(person.name)
```

## Async example

Include this section if the adapter supports async calls. Use the same
model ID and response model as the synchronous example.

```python
import asyncio


async def extract() -> Person:
    client = instructor.from_provider(os.environ["INSTRUCTOR_MODEL"], async_client=True)
    return await client.create(
        response_model=Person,
        messages=[{"role": "user", "content": "Mina is 32 years old."}],
    )


person = asyncio.run(extract())
```

## Provider-specific behavior

- Link to the [supported modes](../modes-comparison.md) and
  [model defaults](../integrations/model-selection.md).
- Explain additional credentials, endpoint settings and limitations that
  affect a real request. Link to the provider's model availability page.
- For streaming, state whether the adapter yields [partial snapshots](../concepts/partial.md),
  [validated records](../concepts/iterable.md) or both.
- Test the quickstart with a mock SDK transport. Assert the destination,
  credentials, model ID, schema and number of requests. Check the [contribution guide](../contributing.md)
  before adding a new example to the live suite.
