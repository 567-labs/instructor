---
title: Frequently Asked Questions
description: Common questions and answers about using Instructor
---

# Frequently Asked Questions

This page answers common questions about using Instructor with various LLM providers.

## General Questions

### What is Instructor?

Instructor is a library that makes it easy to get structured data from Large Language Models (LLMs). It uses Pydantic to define output schemas and provides a consistent interface across different LLM providers.

### How does Instructor work?

Pass a Python type to `response_model`. Instructor describes the type to the provider, parses the answer and validates it with Pydantic. If validation fails and another attempt is allowed, Instructor sends feedback so the model can correct its answer.

### Which LLM providers does Instructor support?

See the [registered prefixes and install extras](concepts/from_provider.md#supported-providers). The [integration guides](integrations/index.md) also cover services that require a custom endpoint or a caller-owned SDK client.

### What's the difference between various modes?

The mode controls how Instructor requests structured output. For example, `Mode.TOOLS` uses tool calls and `Mode.MD_JSON` asks for JSON in the prompt. Native schema support varies. OpenAI calls it through `Mode.JSON_SCHEMA` and Google Gen AI through `Mode.JSON`.

Start with the [provider and model default](concepts/from_provider.md#default-modes). Before overriding it, check the [mode table](modes-comparison.md) and the model's capabilities.

## Installation and Setup

### How do I install Instructor?

Install the [extra](installation.md) for the provider you call. For example, run `uv add "instructor[openai]"` to use OpenAI or OpenRouter. To use OpenAI and Anthropic, run `uv add "instructor[openai,anthropic]"`. The base package ships without provider SDKs.

### What environment variables do I need?

For the [OpenAI](integrations/openai.md), [Anthropic](integrations/anthropic.md), [Google](integrations/google.md) and [OpenRouter](integrations/openrouter.md) quickstarts, set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY` or `OPENROUTER_API_KEY`, respectively. Only the provider before the first slash needs credentials. For example, `openrouter/google/gemini-3.8-flash` uses an OpenRouter key.

## Common Issues

### Why is my model not returning structured data?

Common reasons include:

1. Using the wrong mode for your provider
2. Complex schema that confuses the model
3. Insufficient context in your prompt
4. Using a model that doesn't support function/tool calling

Try simplifying your schema or providing clearer instructions in your prompt.

### How do I handle validation errors?

Set `max_retries` on the extraction call. In this example, the OpenAI SDK sends each request once. Instructor allows one more attempt if the answer fails validation.

```python
import instructor
from pydantic import BaseModel, Field


class Person(BaseModel):
    name: str
    age: int = Field(ge=0)


client = instructor.from_provider("openai/gpt-6-luna", max_retries=0)
messages: list[instructor.Message] = [{"role": "user", "content": "John is 30."}]
person = client.create(response_model=Person, messages=messages, max_retries=1)
```

See [handling failed attempts](learning/validation/retry_mechanisms.md#handling-retry-failures) for how to catch `InstructorRetryException`.

### Can I see the raw response from the LLM?

Replace the last line above with `create_with_completion`. It returns the validated value and the [provider response](concepts/raw_response.md) from the same call.

```python
person, completion = client.create_with_completion(
    response_model=Person, messages=messages, max_retries=1
)
```

### How do I stream large responses?

Use [`create_partial`](concepts/partial.md) for previews of one record. Fields may be missing or change as the response arrives.

```python
for partial in client.create_partial(response_model=Person, messages=messages):
    print(partial.name)
```

For a stream of validated records, use [`create_iterable`](concepts/iterable.md).

## Performance and Costs

### How can I optimize token usage?

Keep descriptions and prompts concise. Inspect [usage across attempts](concepts/usage.md) and use `validation_feedback="compact"` for shorter corrections. A [token budget](concepts/retrying.md#limit-validation-retry-cost) can stop additional attempts after a failed validation. For repeated inputs, consider [response caching](concepts/caching.md).

### How do I handle rate limits?

For OpenAI and Anthropic, the SDK already retries eligible HTTP errors. Configure that limit on `from_provider` or on your own SDK client. Instructor's integer limit on `create` controls validation retries. To manage rate limits within Instructor, disable SDK retries and pass a complete [Tenacity policy](concepts/retrying.md#error-specific-retries) to the call.

## Advanced Usage

### How do I use Instructor with FastAPI?

Reuse an async client across requests and await the extraction in your endpoint. Install `fastapi` alongside `instructor[openai]`.

```python
from fastapi import FastAPI
from pydantic import BaseModel
import instructor

app = FastAPI()
client = instructor.from_provider("openai/gpt-6-luna", async_client=True)


class UserInfo(BaseModel):
    name: str
    age: int


@app.post("/extract")
async def extract_user_info(text: str) -> UserInfo:
    return await client.create(
        response_model=UserInfo,
        messages=[{"role": "user", "content": text}],
    )
```

### How do I use Instructor with async code?

Use `async_client=True` and `await client.create(...)` as in the FastAPI example. For a standalone script, see the [async quickstart](concepts/from_provider.md#async-clients).

### Where can I get more help?

- [Discord community](https://discord.gg/bD9YE9JArw)
- [GitHub issues](https://github.com/567-labs/instructor/issues)
- [Twitter @jxnl](https://twitter.com/jxnlco)
