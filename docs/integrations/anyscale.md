---
title: Use a private Anyscale deployment
description: Wrap an OpenAI-compatible Anyscale service using an explicit deployment URL.
---

# Use a private Anyscale deployment

Install `instructor[openai]`. Set `ANYSCALE_API_KEY` to the bearer token for
your [Anyscale service](https://docs.anyscale.com/llm/serving) and supply its
OpenAI-compatible `base_url`. Use the model ID served by that deployment.

Instructor 2.0 has no shared Anyscale endpoint. It requires the destination
before creating a client, even if `OPENAI_BASE_URL` is set.

## Basic example

```python
import os

import instructor
from pydantic import BaseModel


class Person(BaseModel):
    name: str
    age: int


client = instructor.from_provider(
    "anyscale/" + os.environ["ANYSCALE_MODEL"],
    base_url=os.environ["ANYSCALE_BASE_URL"],
)
person = client.create(
    messages=[{"role": "user", "content": "Extract the person. Jason is 25."}],
    response_model=Person,
)
print(person)
```

For asynchronous inference, pass `async_client=True` and await `client.create`.
You can also pass an existing OpenAI client with your deployment URL to
`instructor.from_anyscale`. Choose a [mode](../modes-comparison.md) the deployed
model supports.
