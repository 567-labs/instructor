---
title: Structured outputs in Python
description: Extract data into Pydantic models with OpenAI, Anthropic, Google or OpenRouter. Validate responses, retry failed requests, and stream completed records in Python.
---

# Structured LLM outputs in Python with Instructor {#instructor-top-multi-language-library-for-structured-llm-outputs}

Define the fields you need in a Pydantic model and pass it to Instructor as `response_model`. Instructor sends the schema to your LLM, validates the response, and returns a Python object.

[![PyPI - Version](https://img.shields.io/pypi/v/instructor?style=flat-square&logo=pypi&logoColor=white&label=PyPI)](https://pypi.org/project/instructor/)
[![License](https://img.shields.io/github/license/567-labs/instructor?style=flat-square&color=blue)](https://github.com/567-labs/instructor/blob/main/LICENSE)
[![GitHub Repo stars](https://img.shields.io/github/stars/567-labs/instructor?style=flat-square&logo=github&logoColor=white)](https://github.com/567-labs/instructor)
[![Downloads](https://img.shields.io/pypi/dm/instructor?style=flat-square&logo=pypi&logoColor=white&label=Downloads)](https://pypi.org/project/instructor/)
[![Discord](https://img.shields.io/discord/1192334452110659664?style=flat-square&logo=discord&logoColor=white&label=Discord)](https://discord.gg/bD9YE9JArw)
[![Twitter Follow](https://img.shields.io/twitter/follow/jxnlco?style=flat-square&logo=twitter&logoColor=white)](https://twitter.com/jxnlco)

## What is Instructor?

Instructor is a Python library for extracting structured data from text, images, and documents. If a record fails validation, Instructor can send the error back to the LLM and retry.

- [Extract your first record](./getting-started.md) or [learn how response models work](./start-here.md).
- [Stream a list of completed records](./concepts/iterable.md) or [watch one record fill in](./concepts/partial.md).
- [Classify and score content with typed decisions](./concepts/decisions.md) with the `decisions` extra.

For agent workflows, see [PydanticAI](https://ai.pydantic.dev/).

## Quick Start

Use Python 3.10 or later. Choose the OpenAI extra for the example below. See the [installation guide](./installation.md) for other providers.

=== "pip"
    ```bash
    pip install "instructor[openai]"
    ```

=== "uv"
    ```bash
    uv add "instructor[openai]"
    ```

=== "poetry"
    ```bash
    poetry add "instructor[openai]"
    ```

### Extract Structured Data

Set `OPENAI_API_KEY` in your environment. This example asks GPT-6 Luna to extract three fields from a sentence.

```python
import instructor
from pydantic import BaseModel


class Person(BaseModel):
    name: str
    age: int
    occupation: str


client = instructor.from_provider("openai/gpt-6-luna")

# Extract structured data from natural language
person = client.create(
    response_model=Person,
    messages=[
        {"role": "user", "content": "Extract: John is a 30-year-old software engineer"}
    ],
)
print(person)  # Person(name='John', age=30, occupation='software engineer')
```

`client.chat.completions.create()` remains available. To use the
[async client](./concepts/from_provider.md#async-clients), pass
`async_client=True` and await `client.create()`.

## Complex Schemas & Validation

Use Python types for nested data and Pydantic constraints for rules you can
check locally. For example, each ticket needs a priority and an estimate in
half-hour increments.

```python
from typing import Literal

from pydantic import BaseModel, Field


class Ticket(BaseModel):
    title: str
    priority: Literal["low", "medium", "high"]
    hours: float = Field(gt=0, multiple_of=0.5)


class SupportCase(BaseModel):
    customer: str
    tickets: list[Ticket] = Field(min_length=1)
```

Pass `SupportCase` as `response_model` and describe the tickets in your
message. A failed validation can trigger another request with
[feedback](./concepts/reask_validation.md).

## Supported LLM Providers

Use `from_provider` to select a provider and model. Check the [integration guide](./integrations/index.md) for supported modes, SDKs, and credentials.

[:material-star: Star the Repo](https://github.com/567-labs/instructor){: .md-button .md-button--primary } [:material-book-open-variant: Cookbooks](./examples/index.md){: .md-button } [:material-lightbulb: Prompting Guide](./prompting/index.md){: .md-button }

### Provider Examples

Change the model string in the quick start to use another provider. Install its extra and set the matching key.

<!-- BEGIN generated quick starts -->

| Provider | Model string | Package | API key variable |
| --- | --- | --- | --- |
| [OpenAI](integrations/openai.md) | `openai/gpt-6-luna` | `instructor[openai]` | `OPENAI_API_KEY` |
| [Anthropic](integrations/anthropic.md) | `anthropic/claude-haiku-5-5` | `instructor[anthropic]` | `ANTHROPIC_API_KEY` |
| [Google](integrations/google.md) | `google/gemini-3.8-flash` | `instructor[google-genai]` | `GOOGLE_API_KEY` |
| [OpenRouter](integrations/openrouter.md) | `openrouter/google/gemini-3.8-flash` | `instructor[openai]` | `OPENROUTER_API_KEY` |

<!-- END generated quick starts -->

In `openrouter/google/gemini-3.8-flash`, the provider is OpenRouter and the model ID is `google/gemini-3.8-flash`. The client uses the OpenAI SDK and OpenRouter credentials. See [how providers are matched](./concepts/from_provider.md) for aliases, local models and custom endpoints.

With [the CLI extra](./installation.md), run `instructor docs` to open the documentation.

## Citation

If you use Instructor in your research or project, please cite it using:

```bibtex
@software{liu2024instructor,
  author = {Jason Liu and Contributors},
  title = {Instructor: A library for structured outputs from large language models},
  url = {https://github.com/567-labs/instructor},
  year = {2024},
  month = {3}
}
```

## Why use Instructor?

<div class="grid cards" markdown>

- :material-code-tags: **Simple API with Full Prompt Control**

    You write the prompt and choose the response model. Instructor validates the result.

    [:octicons-arrow-right-16: Explore Concepts](./concepts/models.md)

- :material-translate: **Multi-Language Support**

    Simplify structured data extraction from LLMs with type hints and validation.

    [:simple-python: Python](https://python.useinstructor.com) · [:simple-typescript: TypeScript](https://js.useinstructor.com) · [:simple-ruby: Ruby](https://ruby.useinstructor.com) · [:simple-go: Go](https://go.useinstructor.com) · [:simple-elixir: Elixir](https://hex.pm/packages/instructor) · [:simple-rust: Rust](https://rust.useinstructor.com)

- :material-refresh: **Reasking and Validation**

    Automatically reask the model when validation fails, ensuring high-quality outputs. Leverage Pydantic's validation for robust error handling.

    [:octicons-arrow-right-16: Learn about Reasking](./concepts/reask_validation.md)

- :material-repeat-variant: **Streaming Support**

    Stream partial results and iterables with ease, allowing for real-time processing and improved responsiveness in your applications.

    [:octicons-arrow-right-16: Learn about Streaming](./concepts/partial.md)

- :material-code-braces: **Powered by Type Hints**

    Leverage Pydantic for schema validation, prompting control, less code, and IDE integration.

    [:octicons-arrow-right-16: Learn more](https://docs.pydantic.dev/)

- :material-lightning-bolt: **Simplified LLM Interactions**

    Support for [OpenAI](./integrations/openai.md), [Anthropic](./integrations/anthropic.md), [Google](./integrations/google.md), [Vertex AI](./integrations/vertex.md), [Mistral](./integrations/mistral.md), [Ollama](./integrations/ollama.md), [llama-cpp-python](./integrations/llama-cpp-python.md), [Cohere](./integrations/cohere.md), [LiteLLM](./integrations/litellm.md).

    [:octicons-arrow-right-16: See Hub](./integrations/index.md)

</div>


### Using Hooks

[Hooks](./concepts/hooks.md) can count requests or record error types.
Avoid logging complete messages, replies or credentials.

## Type Inference & Advanced Methods

Choose a method by the result you need. For the `Person` type above, the
[client methods](./api.md) return the following.

| Method | Result |
| --- | --- |
| `create` | One validated `Person` |
| [`create_with_completion`](./concepts/raw_response.md) | The person and the provider response |
| [`create_iterable`](./concepts/iterable.md) | A stream of complete people |
| [`create_partial`](./concepts/partial.md) | Provisional snapshots of one person |

Check the [provider guide](./integrations/index.md) for streaming support.
An incomplete snapshot can contain missing fields or values that change later.

## Frequently Asked Questions

### What is Instructor?

Instructor is a Python library that extracts structured, validated data from Large Language Models (LLMs). It uses Pydantic models to define output schemas and automatically handles validation, retries, and error handling.

### Which LLM providers does Instructor support?

See the [prefix table](./concepts/from_provider.md#supported-providers)
for SDK extras and defaults, and the [mode table](./modes-comparison.md) for supported request formats.

### Do I need to know Pydantic to use Instructor?

Basic Pydantic knowledge helps, but you can get started with simple models. Instructor works with any Pydantic BaseModel, and you can learn advanced features as you need them.

### How does Instructor compare to other libraries?

Instructor focuses specifically on structured outputs with automatic validation and retries. Unlike larger frameworks, Instructor does one thing very well: getting reliable, validated data from LLMs.

### Can I use Instructor with open source models?

Yes! Instructor works with Ollama, llama-cpp-python, and other local models. See our [Ollama integration guide](./integrations/ollama.md) to get started.

### Does Instructor work with async code?

Yes, Instructor fully supports async/await. Use `async_client=True` when creating your client, then use `await client.create()`.

[View all FAQs →](./faq.md)

## Templating

Install `instructor[templates]` to use Jinja. For example, a message
containing `{{ text }}` can use the value in
`context={"text": "John is 30"}`. See [templating](./concepts/templating.md)
for how to share that context with Pydantic validators.

## Validation

Set `max_retries=0` on `create()` to stop after the first validation
attempt. An SDK can also retry network failures. See
[retry settings](./concepts/retrying.md), [token budgets](./concepts/usage.md)
and [caching](./concepts/caching.md) to control additional calls.

## Contributing

Start with the [architecture guide](./architecture.md) or an
[open issue](https://github.com/567-labs/instructor/labels/good%20first%20issue).

## License

This project is licensed under the terms of the MIT License.
