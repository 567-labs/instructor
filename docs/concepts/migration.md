---
title: Upgrade to Instructor 2.0
description: Choose the provider packages you need and keep your existing client or create one with from_provider.
---

# Upgrade to Instructor 2.0

## Choose your dependencies

The base install includes the shared validation and request code. Select the
SDKs you use. For example, a project that uses both OpenAI and Anthropic can run

```sh
uv add "instructor[openai,anthropic]"
```

Use either extra by itself if you only need one SDK. `instructor[legacy]`
restores the previous dependency set. It does not bring back removed APIs.
See the [installation guide](../installation.md) for additional features.

## Keep an existing client

`from_openai`, `from_anthropic` and `from_genai` still wrap native SDK clients.
Keep the wrapper if your application configures its own credentials, transport
or client lifetime. The existing `client.chat.completions.create(...)` and
`client.messages.create(...)` forms still work.

`instructor.patch` continues to support sync and async callables. Replace
deprecated `instructor.apatch` with `instructor.patch` for an async SDK client.

## Create a client from a model ID

Use `from_provider` if you want Instructor to select and construct the SDK.
The first slash separates the provider from the provider's model ID. You
can pass a different model per call.

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6-luna")
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "John is 30 years old."}],
)
```

For async applications pass `async_client=True` and await `client.create(...)`.

## Check changes that can affect your application

- For Google, use `from_genai` and the `google-genai` extra with either the
  [Gemini API](../integrations/google.md) or [Vertex AI](../integrations/vertex.md).
  The previous SDK-specific factories were removed.
- Check [model-specific defaults](../integrations/model-selection.md) if you
  choose the endpoint or tool policy explicitly.
- Replace [deprecated modes](mode-migration.md) and review
  [API changes and SDK minimums](../integrations/deprecations.md).
- Test retries, streaming and tool names against a recorded response.
  Instructor rejects unrelated tool replies and explicit refusals.

See [client configuration](from_provider.md) for connection options and
[provider support](../modes-comparison.md) for the registered modes.
