---
title: Switch providers
slug: unified-provider-interface-with-string-based-initialization
description: Choose a provider and model with one string and keep the same response type and request across providers.
draft: false
date: 2024-04-20
authors:
  - jxnl
categories:
  - Tutorial
---

# Unified Provider Interface with String-Based Initialization

With `from_provider`, you can change the service that handles a
request while keeping the same input and response type. This
example uses Instructor 2.0.

## Working example

Install `instructor[openai]` and set `OPENAI_API_KEY`.

```python
import instructor
from pydantic import BaseModel


class UserInfo(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6-luna")
user = client.create(
    response_model=UserInfo,
    messages=[{"role": "user", "content": "John is 30 years old."}],
)
print(user)
```

To use Claude, install `instructor[anthropic]`, set `ANTHROPIC_API_KEY`
and replace the client string with `anthropic/claude-haiku-5-5`.
Install `instructor[openai,anthropic]` if your application uses both.
Each request goes to the service selected for that client.

## Supported providers

The part before the first slash chooses a registered provider. The rest
is the model ID, including any further slashes. For example,
`openrouter/google/gemini-3.8-flash` sends `google/gemini-3.8-flash`
to OpenRouter using `OPENROUTER_API_KEY`.

The [provider guide](../../concepts/from_provider.md) lists prefixes,
SDK extras and defaults. For a service without its own prefix, see
[OpenAI-compatible endpoints](../../integrations/openai-compatible-gateways.md).

## Mode selection

The mode determines how Instructor requests a structured answer. Start
with the default. If your deployment requires a specific protocol, pass
a supported `mode` to `from_provider`. See [supported modes](../../modes-comparison.md)
and [model-specific request defaults](../../integrations/model-selection.md).

## Async support

Pass `async_client=True` and await `client.create(...)`. The message and
response model stay the same. See the [async example](../../concepts/from_provider.md#async-clients).

## Troubleshooting

An unknown prefix or a missing provider SDK fails during setup. A model
that your account cannot access can fail on the first request. Check the
model ID with the service that hosts it. To switch services, create a
new client. A per-request `model=` changes the ID sent to the existing
service.
