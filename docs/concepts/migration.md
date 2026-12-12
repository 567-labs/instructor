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

Select [optional features](../installation.md#upgrade-from-1x) separately.
`instructor[legacy]` restores the previous base dependencies, including OpenAI.
Removed APIs stay unavailable.

## Keep an existing client

`from_openai`, `from_anthropic` and `from_genai` still wrap native SDK clients.
Keep the wrapper if your application configures its own credentials, transport
or client lifetime. The existing `client.chat.completions.create(...)` and
`client.messages.create(...)` forms still work.

`instructor.patch` continues to support sync and async callables. Replace
deprecated `instructor.apatch` with `instructor.patch` for an async SDK client.

## Create a client from a model ID

With [`from_provider`](from_provider.md), the prefix selects the service.
Set `OPENAI_API_KEY` for this example.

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

- Replace the retired Google SDK wrappers with [`from_genai`](../integrations/genai.md). The `google/` and `gemini/` prefixes select different [initial modes](from_provider.md#supported-providers).
- Check [model-specific defaults](../integrations/model-selection.md) for endpoint changes. Instructor honors an explicit `tool_choice`, which can prevent extraction. Unsupported modes fail during setup.
- Named gateways ignore [OpenAI account and header settings](../integrations/openai-compatible-gateways.md#which-openai-settings-carry-over) in the environment. Pass any required settings explicitly.
- Both [Databricks](../integrations/databricks.md) factories now use the same provider identity. A request may no longer match its old cache entry.
- Test saved [tool replies](../integrations/deprecations.md#matching-a-tool-reply-to-the-request). Handle `IncompleteOutputException` on refusals and token limits, including while consuming streams.
- [Long partial streams](partial.md#reduce-local-processing) emit fewer previews and raise `ValueError` above 1,048,576 characters.
- Instructor no longer runs fine-tuning jobs or captures training data. You can still use a fine-tuned model ID for inference. [File uploads](../cli/files.md) default to `user_data`, and [organization usage reports](../cli/usage.md) require `OPENAI_ADMIN_KEY`.

See the [mode migration guide](mode-migration.md) and
[API replacements and SDK minimums](../integrations/deprecations.md).
