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

For `openrouter/google/gemini-3.8-flash`, the [prefix](../../concepts/from_provider.md)
selects OpenRouter's SDK setup and credentials. Instructor forwards
`google/gemini-3.8-flash` intact. The provider and mode select how Instructor
[prepares and validates each request](../../architecture.md). First-party
[model defaults](../../integrations/model-selection.md) can also change the endpoint.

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

Chat-compatible gateways share request handlers and tests. Follow the
[provider checklist](https://github.com/567-labs/instructor/blob/main/instructor/v2/README.md)
and [regenerate the reference](../../contributing.md#updating-supported-modes-and-models)
when a provider or its defaults change.
