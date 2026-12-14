---
slug: announcing-unified-provider-interface
title: Use one interface across providers
authors:
  - jxnl
  - ivanleomk
categories:
  - instructor
comments: true
date: 2025-05-08
description: How Instructor selects a provider and keeps the model name intact.
draft: false
tags:
  - LLMs
  - Instructor
---

# Use one interface across providers

With `from_provider`, you can reuse the same Pydantic response model
and request code when you switch providers. The client factory takes a
string such as `"google/gemini-3.8-flash"`.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## What is `from_provider()`?

The prefix before the first slash selects the provider. Everything after
it is the model ID. For example, `openrouter/google/gemini-3.8-flash`
sends `google/gemini-3.8-flash` to OpenRouter using OpenRouter credentials.
Switching to `google/gemini-3.8-flash` uses Google's SDK and credentials.
It matters which service you intend to send your data to.

## Example usage

Install `instructor[google-genai]` and set `GOOGLE_API_KEY` for this
example. The model name is set once when constructing the client.

```python
import instructor
from pydantic import BaseModel


class Person(BaseModel):
    name: str
    age: int


client = instructor.from_provider("google/gemini-3.8-flash")
person = client.create(
    messages=[{"role": "user", "content": "Alice is 30."}],
    response_model=Person,
)
print(person)
```

To use OpenAI, install `instructor[openai]`, set `OPENAI_API_KEY` and
change the string to `"openai/gpt-6-luna"`. The extraction call stays
the same. An override such as `create(model="...")` changes the model
within the current provider. To switch providers, create another client.

### Async support

Pass `async_client=True` to the factory and await `client.create(...)`.
If you already have a configured SDK client, pass it to the matching
wrapper, such as `instructor.from_openai(sdk, model="gpt-6-luna")`.

### Provider specific parameters

The client chooses a default mode. If you request an explicit mode, check
the [supported modes](../../modes-comparison.md) and any model-specific
requirements in the [provider guide](../../integrations/index.md).

### Type completion

Your editor can suggest model strings. Unlisted model names also work with
a registered prefix if the provider serves them.

See [how providers are matched](../../concepts/from_provider.md) for
aliases, dependencies and defaults. The [architecture guide](../../architecture.md)
explains how a provider and mode select a request handler.
