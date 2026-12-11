---
title: Wrap or patch an SDK client
description: Choose a provider factory, wrap an existing SDK client or patch a single completion method.
---

# Patching

Use [`from_provider("provider/model")`](from_provider.md) when Instructor
should construct the SDK client. If you already own a client, use a matching
factory such as `from_openai`, `from_anthropic` or `from_genai`. These
factories return an Instructor wrapper and leave the original client usable.

## How patching works

The wrapper selects a handler for the provider and mode. On a structured
request it converts `response_model` into the provider's request format,
renders templates with `context`, calls the SDK and validates the answer.
A retryable validation failure can send the provider a correction. With the
shared wrapper, `response_model=None` returns the raw SDK result.

Use `client.create(...)` across providers. Existing
`client.chat.completions.create(...)` and `client.messages.create(...)`
calls on an Instructor wrapper use the same method.

## Wrap an existing client

This example uses `instructor[openai]` with `OPENAI_API_KEY`. The application
owns the SDK client, sets its timeout and closes it after use.

```python
import instructor
from openai import OpenAI
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


with OpenAI(timeout=10.0, max_retries=0) as sdk:
    client = instructor.from_openai(sdk, model="gpt-6-luna")
    user = client.create(
        response_model=User,
        messages=[{"role": "user", "content": "John is 30 years old."}],
        max_retries=0,
    )
```

The two retry settings disable different work. The SDK can retry HTTP
requests. By default, the Instructor client allows three more validation
attempts after an invalid answer. See [attempt counts and timeouts](retrying.md).
For async calls, wrap an `AsyncOpenAI` client and await `client.create(...)`.

## Default modes by provider

`from_provider` chooses an initial mode from the provider prefix and, for
some providers, the model ID. An explicit `mode` must be supported by that
adapter. See [provider matching and defaults](from_provider.md) and the
[mode compatibility list](../modes-comparison.md#mode-compatibility-list).

### JSON mode

Providers implement `Mode.JSON` differently. Some also offer
`Mode.JSON_SCHEMA` for native schema constraints or `Mode.MD_JSON` for
JSON in text. Instructor still validates the returned data locally.

## Manual patching (advanced)

`instructor.patch(create=...)` returns a wrapped callable.
`instructor.patch(sdk)` replaces `sdk.chat.completions.create` **in place**.
Both accept synchronous or asynchronous methods. The defaults are
`Provider.OPENAI`, `Mode.TOOLS` and one validation retry. Supply the
model on the call.

```python
import instructor
from openai import OpenAI
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


with OpenAI(max_retries=0) as sdk:
    create = instructor.patch(create=sdk.chat.completions.create)
    user = create(
        model="gpt-6-luna",
        response_model=User,
        messages=[{"role": "user", "content": "John is 30 years old."}],
        max_retries=0,
    )
```

A direct patch stays on the supplied SDK method. Use the OpenAI wrapper
for [automatic model routing](../integrations/model-selection.md#openai-request-defaults).
For a custom callable, choose a registered `provider` and `mode` matching
its request and response format. See the [migration guide](migration.md).
