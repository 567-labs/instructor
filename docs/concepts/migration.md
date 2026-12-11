---
title: Upgrade to Instructor 2.0
description: Choose the provider packages you need and keep your existing client or create one with from_provider.
---

# Upgrade to Instructor 2.0

## Choose your dependencies

Instructor 2.0 requires Python 3.10+ and Pydantic 2.8+ (2.12+ on Python
3.14 and later). The base install includes validation and request handling.
Select the SDKs you use. A project that uses both OpenAI and Anthropic can run

```sh
uv add "instructor[openai,anthropic]"
```

Use either extra by itself if you only need one SDK. Add `templates` for
Jinja prompts, `media` to fetch remote files or `cli` for terminal commands.
`instructor[legacy]` restores the previous base dependencies, including the
OpenAI SDK. It does not bring back removed APIs. See the [installation
guide](../installation.md) for all extras.

## Keep an existing client

`from_openai`, `from_anthropic` and `from_genai` still wrap native SDK clients.
Keep the wrapper if your application configures its own credentials, transport
or client lifetime. The existing `client.chat.completions.create(...)` and
`client.messages.create(...)` forms still work.

`instructor.patch` continues to support sync and async callables. Replace
deprecated `instructor.apatch` with `instructor.patch` for an async SDK client.

## Create a client from a model ID

Use `from_provider` if you want Instructor to select and construct the SDK.
The first slash separates a case-sensitive provider prefix from the full
model ID. A per-call `model=` changes the ID while keeping the same provider,
credentials and initial mode.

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
  The previous SDK-specific factories were removed. The `google/` and
  `gemini/` prefixes select different [initial modes](from_provider.md#supported-providers).
- An unsupported explicit mode fails during setup. [Databricks](../integrations/databricks.md)
  now uses the same provider identity whether you supply the SDK client or
  let Instructor create it. Old response-cache entries can miss after the change.
- Check [model-specific defaults](../integrations/model-selection.md) if you
  choose the endpoint or tool policy explicitly.
- Replace [deprecated modes](mode-migration.md) and review
  [API changes and SDK minimums](../integrations/deprecations.md).
- The [usage CLI](../cli/usage.md) now requires `OPENAI_ADMIN_KEY` for
  organization reporting. Project keys and local price estimates are no
  longer supported.
- Test retries, streaming and tool names against a recorded response.
- Treat partial snapshots as previews. [Long streams](partial.md#reduce-local-processing)
  emit fewer intermediate updates and stop at 1,048,576 characters.
  Instructor rejects unrelated tool replies and explicit refusals.

See [client configuration](from_provider.md) for connection options and
[provider support](../modes-comparison.md) for the registered modes.
