---
title: LLM providers
description: Choose the hosting service, install its SDK, and select a model for structured outputs.
---

# LLM provider integrations for structured outputs in Python

Choose the service that should receive your request. In `provider/model`,
the first slash separates the service from its model ID. For example,
`google/gemini-3.8-flash` calls Google directly, while
`openrouter/google/gemini-3.8-flash` sends `google/gemini-3.8-flash`
to OpenRouter.

<div class="grid cards" markdown>

- **[OpenAI](openai.md)**

    Install `instructor[openai]` and set `OPENAI_API_KEY`.
    Use Chat Completions or [Responses](openai-responses.md).

- **[Anthropic Claude](anthropic.md)**

    Install `instructor[anthropic]` and set `ANTHROPIC_API_KEY`.
    Use Messages for tool calls or native structured text.

- **[Google Gemini](google.md)**

    Install `instructor[google-genai]`. Use `GOOGLE_API_KEY`
    or [Vertex AI](vertex.md) with a Cloud project.

- **[OpenRouter](openrouter.md)**

    Install `instructor[openai]` and set `OPENROUTER_API_KEY`.
    OpenRouter chooses the upstream endpoint for your model ID.

</div>

## Getting started

Install just the SDK you use, then pass the provider and model to
[`from_provider`](../concepts/from_provider.md). To run this example,
install `instructor[openai]` and set `OPENAI_API_KEY`.

```python
import instructor
from pydantic import BaseModel


class UserInfo(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6-luna")
response = client.create(
    response_model=UserInfo,
    messages=[{"role": "user", "content": "Extract the name and age. Mina is 32."}],
)
print(response)
```

Change the client string to switch services and keep the same request.
For async calls, pass `async_client=True` and await `client.create(...)`.

### Manual client setup

To keep your SDK client's existing credentials, connection pool and
endpoint, use the matching wrapper. Pass the model ID as the SDK
expects it, without the Instructor prefix.

```python
from openai import OpenAI

sdk = OpenAI()
client = instructor.from_openai(sdk, model="gpt-6-luna")
```

## Provider modes

The [prefix and extra table](../concepts/from_provider.md#supported-providers)
lists initial modes. The [mode comparison](../modes-comparison.md) shows
what each adapter implements. Check [model-specific defaults](model-selection.md)
and your provider's catalog for the features of your deployment.

## More integration guides

- **Cloud platforms** — [Azure OpenAI](azure.md), [Bedrock](bedrock.md), [Databricks](databricks.md), [Anyscale](anyscale.md), [Google Gen AI SDK](genai.md)
- **Native SDKs** — [Cerebras](cerebras.md), [Cohere](cohere.md), [Fireworks](fireworks.md), [Groq](groq.md), [Mistral](mistral.md), [Writer](writer.md), [xAI](xai.md)
- **OpenAI-compatible APIs and routers** — [DeepSeek](deepseek.md), [Together AI](together.md), [Perplexity](perplexity.md), [SambaNova](sambanova.md), [TrueFoundry](truefoundry.md), [LiteLLM](litellm.md), [other gateways](openai-compatible-gateways.md)
- **Local servers** — [Ollama](ollama.md), [llama-cpp-python](llama-cpp-python.md), [Cortex](cortex.md)

## Common features

Use [response models](../concepts/models.md) and [validation](../concepts/validation.md)
to describe the result. For incremental output, see [partial](../concepts/partial.md)
and [iterable](../concepts/iterable.md) streaming. Monitor calls with
[hooks](../concepts/hooks.md) and control [retry costs](../concepts/usage.md).

## Need help?

Check [deprecated APIs](deprecations.md), browse the [examples](../examples/index.md)
or search [GitHub issues](https://github.com/567-labs/instructor/issues).
