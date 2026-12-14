---
title: Structured outputs with LiteLLM
description: Use a LiteLLM completion function with Instructor and inspect usage from the same request.
---

# Structured outputs with LiteLLM

## Quick Start

Install `instructor[litellm]` and configure credentials for the provider
LiteLLM will call. For this example, set `OPENAI_API_KEY`.

Instructor strips `litellm/` and passes the remaining ID to LiteLLM's
`completion` function. LiteLLM chooses the upstream provider. Instructor
uses the OpenAI Chat Completions format to request and validate the answer.

## Sync Example {#simple-user-example-sync}

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("litellm/gpt-5.4-mini")
user, completion = client.create_with_completion(
    response_model=User,
    messages=[{"role": "user", "content": "Jason is 25 years old."}],
)
print(user)
print(completion.usage)
```

Use `client.create(...)` if you only need the record. An ID such as
`litellm/azure/my-deployment` sends `azure/my-deployment` to LiteLLM.

## Async Example {#simple-user-example-async}

Set `async_client=True` to select `litellm.acompletion`, then
[await the request](../concepts/from_provider.md#async-clients).
You can also wrap a completion function you already configured with
`instructor.from_litellm(completion_fn, model=route)`.

## Cost Calculation

For models in LiteLLM's price catalog, estimate cost from the completion
you already received.

```python
from litellm import completion_cost

cost = completion_cost(completion_response=completion)
print(cost)
```

The estimate depends on LiteLLM's pricing and the usage in the response.
Check your provider's billing records for actual charges. See
[LiteLLM token usage](https://docs.litellm.ai/docs/completion/token_usage)
and [Instructor retry budgets](../concepts/usage.md).
