---
title: Choose a provider and model
description: See how from_provider matches a model string to an SDK, credentials and an output mode. Find the install extra for each prefix.
---

# Using from_provider

<!-- These IDs preserve links to sections merged in the 2.0 guide. -->
<div id="why-use-from_provider"></div>

`instructor.from_provider("provider/model")` creates a client for one provider.
Pass a Python type to `client.create()` to describe the result and validate it.

## Basic usage

Run `uv pip install "instructor[openai]"` and set `OPENAI_API_KEY`.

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
print(user.name, user.age)
```

<div id="switching-between-providers"></div>

To use Claude, install `instructor[anthropic]`, set `ANTHROPIC_API_KEY` and
change the string to `anthropic/claude-haiku-5-5`. The `create()` call stays
the same. [Install both SDKs](../installation.md) with
`uv pip install "instructor[openai,anthropic]"`.

## Provider string format

Instructor splits the string at the **first slash**. The prefix must match a
registered name exactly, including case. Everything after it becomes the
default model ID, including any capital letters and additional slashes.

For example, set `OPENROUTER_API_KEY` and inspect this client without sending
a prompt.

```python
import instructor

client = instructor.from_provider("openrouter/google/gemini-3.8-flash")
assert client.provider is instructor.Provider.OPENROUTER
assert client.default_model == "google/gemini-3.8-flash"
```

Here the OpenAI SDK sends requests to OpenRouter using the OpenRouter key.
The `google/` inside the model ID stays part of that ID. You don't need the
Google SDK or a Google API key.

Pass `model=` to `create()` to override the ID for one request. Use the ID
as the provider expects it, such as `google/gemini-3.8-flash` on OpenRouter.
The client keeps its provider, credentials and initial mode. To switch
providers, create another client.

## Supported providers

Install the extra for your prefix, for example `uv pip install "instructor[google-genai]"`.
Instructor loads the selected SDK on demand. A shared SDK can serve several providers,
each with its own endpoint, credentials and [registered modes](../modes-comparison.md#mode-compatibility-list).

<!-- BEGIN generated prefixes -->

| Provider prefixes | SDK extra | Initial mode |
| --- | --- | --- |
| `anthropic` | `anthropic` | `TOOLS` |
| `anyscale`, `atlascloud`, `azure`, `azure_openai`, `databricks`, `deepseek`, `hubris`, `manifest`, `minimax`, `openai`, `openrouter`, `orcarouter`, `requesty`, `together`, `zai`, `zhipuai` | `openai` | `TOOLS` |
| `bedrock` | `bedrock` | [By model](#default-modes) |
| `cerebras` | `cerebras-cloud-sdk` | `TOOLS` |
| `cohere` | `cohere` | `TOOLS` |
| `fireworks` | `fireworks-ai` | `TOOLS` |
| `gemini` | `google-genai` | `JSON` |
| `generative-ai`, `google`, `vertexai` | `google-genai` | `TOOLS` |
| `groq` | `groq` | `TOOLS` |
| `litellm` | `litellm` | `TOOLS` |
| `mistral` | `mistral` | `TOOLS` |
| `ollama` | `openai` | [By model](#default-modes) |
| `perplexity`, `sarvam` | `openai` | `MD_JSON` |
| `writer` | `writer` | `TOOLS` |
| `xai` | `xai` | `TOOLS` |

<!-- END generated prefixes -->

- [Azure](../integrations/azure.md) accepts `azure/` and `azure_openai/`. The model ID is your deployment name.
- [Google](../integrations/google.md) starts in `TOOLS` with `google/` and in `JSON` with `gemini/`, even for the same model. Use `google/` in place of the deprecated `generative-ai/` prefix.
- [Vertex AI](../integrations/vertex.md) uses the same SDK. Use `vertexai/` with a project or pass `vertexai=True` (also spelled `enterprise=True`) with `google/`.
- [Anyscale](../integrations/anyscale.md) needs your deployment's `base_url`. [Databricks](../integrations/databricks.md) needs your workspace URL.
- [Decisions](decisions.md) has a separate client. With `mode=instructor.Mode.DECISIONS`, use `openai/`, `openrouter/` or `typesafe/` and install `instructor[decisions]`.

<div id="mode-overrides"></div>

## Default modes

The initial mode tells Instructor how to request structured data. Set
`mode=` on `from_provider()` to override it. The factory checks an explicit
mode locally before creating the SDK client. Instructor doesn't probe models
or try another provider.

Two prefixes use the model ID to choose the initial mode.

- [Bedrock](../integrations/bedrock.md) uses `TOOLS` if the ID contains `anthropic` or `claude`, ignoring case. Other IDs use `MD_JSON`. The same rule applies to `from_bedrock(sdk, model=...)`. Without a model, the wrapper starts in `TOOLS`.
- [Ollama](../integrations/ollama.md#mode-selection) uses `TOOLS` for names it recognizes, including Llama 3.2 and Qwen3. Other names use `JSON`. Set the mode explicitly for a custom alias.

Some defaults apply **per request**. For example, an OpenAI structured call
in `TOOLS` mode can use Responses for a recognized model on an OpenAI API
host. A gateway URL keeps Chat Completions. See the [exact model rules](../integrations/model-selection.md)
and [how the handlers are selected](../architecture.md#how-providers-are-matched).

## Async clients

Set `async_client=True` and await `create()`. The matching rules stay the same.

```python
import asyncio

import instructor


async def main() -> None:
    client = instructor.from_provider("openai/gpt-6-luna", async_client=True)
    age = await client.create(
        response_model=int,
        messages=[{"role": "user", "content": "How old is John? John is 30."}],
    )
    print(age)


asyncio.run(main())
```

## Advanced configuration

<div id="custom-api-keys"></div>
<div id="environment-variables"></div>
<div id="provider-specific-options"></div>

Use the [provider's environment variables](../integrations/index.md) or
pass `api_key=` when creating a client. For a custom gateway, use its
trusted `base_url` and its own key. The `openai/` prefix keeps the OpenAI
SDK's [environment settings](../integrations/openai-compatible-gateways.md#which-openai-settings-carry-over)
even with a custom URL.

<div id="comparison-with-other-methods"></div>
<div id="from_provider-vs-manual-patching"></div>
<div id="from_provider-vs-provider-specific-functions"></div>

### Wrap an existing SDK client

Use a provider factory such as `from_anthropic`, `from_genai` or
`from_openai` when you already manage the SDK client. Keep it open for
the lifetime of the wrapper. Pass the model ID without the Instructor prefix.

```python
from openai import OpenAI

import instructor

with OpenAI() as sdk:
    client = instructor.from_openai(sdk, model="gpt-6-luna")
    assert client.client is sdk
```

`from_openai` selects the OpenAI adapter even if the SDK's URL points
elsewhere. The SDK keeps its own methods. See [patching](patching.md) to
modify a Chat Completions method in place.

<div id="best-practices"></div>
<div id="caching"></div>

### Limit provider calls

- Reuse the client. Call `create_with_completion()` to get the parsed value and the SDK response together.
- With OpenAI or Anthropic, set `max_retries=0` on `from_provider()` to disable SDK transport retries. Set it on `create()` to disable additional Instructor attempts. Use both for a single attempt.
- Use [caching](caching.md) for repeated requests. If you allow retries, use [compact feedback](reask_validation.md#shorter-corrections) to shorten corrections and a [token budget](retrying.md#limit-validation-retry-cost) to decide when to stop.

<div id="troubleshooting"></div>
<div id="provider-not-found"></div>
<div id="import-errors"></div>
<div id="invalid-model-string"></div>

## Error handling

An empty prefix, a missing model ID or an unknown prefix raises
`ConfigurationError`. If it names a missing SDK, install the suggested
extra. An unsupported mode raises `ModeError` with the registered choices.
The provider can still reject a model or mode your account cannot use.

<div id="related-documentation"></div>

See [error handling](error_handling.md) and the [provider guides](../integrations/index.md)
for credentials and endpoint-specific options.
