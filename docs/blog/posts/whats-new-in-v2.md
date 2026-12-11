---
authors:
  - jxnl
categories:
  - instructor
comments: true
date: 2026-05-11
description: How Instructor 2.0 matches providers, validates requests and keeps SDKs optional.
draft: false
slug: whats-new-in-instructor-v2
tags:
  - Instructor
  - Structured Outputs
  - Providers
  - Python
---

# What's new in Instructor v2?

Instructor 2.0 keeps the familiar `create(response_model=..., messages=...)`
call. The base install is smaller, and you choose which provider SDKs to
install. Providers now share request and validation code where their
protocols agree.

<!-- more -->

## What stays familiar

Install `instructor[openai]` and set `OPENAI_API_KEY` for this example.

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6-luna")
user = client.create(
    messages=[{"role": "user", "content": "Jason is 36."}],
    response_model=User,
)
print(user.name)
```

You can still use `client.chat.completions.create` or `client.messages.create`.
If your application already owns an SDK client, keep it and use the matching
wrapper, such as `from_openai` or `from_anthropic`. That preserves your
transport, tracing and connection pool.

## What changed under the hood

Consider `openrouter/google/gemini-3.8-flash`.

1. Instructor matches the exact prefix `openrouter`. The string
   `google/gemini-3.8-flash` stays intact as the model ID.
2. The provider specification supplies the default mode. If you choose a
   mode explicitly, the factory checks it before constructing the SDK client.
3. The builder configures the OpenAI SDK for OpenRouter. The client keeps
   its OpenRouter identity. It sends requests using OpenRouter credentials.
4. For a structured request, the provider and mode select how Instructor
   prepares the input, parses the answer and formats validation feedback.

This selection needs no model probe. A request can override the model ID
without switching providers. Some first-party models need specific options
or endpoints, such as OpenAI Responses. See
[model defaults](../../integrations/model-selection.md),
[the prefix reference](../../concepts/from_provider.md) and
[the request flow](../../architecture.md).

## Is this a breaking change?

Yes. Install the extras your application uses. For both OpenAI and
Anthropic, use `instructor[openai,anthropic]`. The `legacy` extra restores
the old dependency set only. Applications that used the retired Google
SDK wrappers need `instructor[google-genai]` and `from_genai` or a
[Google provider prefix](../../integrations/google.md).

Some saved responses that passed earlier validation now fail, including
unrelated tool replies. Refusals and incomplete outputs can also stop
extraction. Review the [migration guide](../../concepts/migration.md),
[API changes](../../integrations/deprecations.md) and
[changelog](https://github.com/567-labs/instructor/blob/main/CHANGELOG.md)
before upgrading.

## What changes for contributors

A gateway that speaks an existing protocol can share its handlers. For
example, adding a Chat Completions gateway usually starts with its
provider identity, endpoint and supported modes. A different wire format
belongs in a provider adapter. Shared tests cover mode selection and
dispatch. Add a recorded response or a small property test for a new
failure case, then regenerate the provider reference.

See [adding a provider](https://github.com/567-labs/instructor/blob/main/instructor/v2/README.md)
and [running the checks](../../contributing.md) for the exact files and commands.
