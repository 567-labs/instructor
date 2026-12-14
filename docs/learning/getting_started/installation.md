---
title: Provider setup
description: Choose the Python package and API key for OpenAI, Claude, Gemini, OpenRouter, Cohere or Mistral. Test your client with a structured extraction.
---

# Set up your LLM provider {#instructor-installation-guide-setup-for-llm-structured-outputs}

Once you've [installed Instructor](../../installation.md), choose a provider and set its credentials in the environment where you run Python.

## Choose an SDK and API key

Install the extra for each provider you use. If you use a uv project, replace `python -m pip install` with `uv add`.

| Provider | Install command | Environment variable |
| --- | --- | --- |
| [OpenAI](../../integrations/openai.md) | `python -m pip install "instructor[openai]"` | `OPENAI_API_KEY` |
| [Anthropic Claude](../../integrations/anthropic.md) | `python -m pip install "instructor[anthropic]"` | `ANTHROPIC_API_KEY` |
| [Google Gemini](../../integrations/google.md) | `python -m pip install "instructor[google-genai]"` | `GOOGLE_API_KEY` |
| [OpenRouter](../../integrations/openrouter.md) | `python -m pip install "instructor[openai]"` | `OPENROUTER_API_KEY` |
| [Cohere](../../integrations/cohere.md) | `python -m pip install "instructor[cohere]"` | `CO_API_KEY` |
| [Mistral](../../integrations/mistral.md) | `python -m pip install "instructor[mistral]"` | `MISTRAL_API_KEY` |

For [LiteLLM](../../integrations/litellm.md), install `instructor[litellm]` and configure credentials for the underlying provider. See [matching rules and defaults](../../concepts/from_provider.md) for local models, aliases and gateways.

## Set your API key

For the OpenAI example below, replace the placeholder with your key. Run Python from the same shell.

=== "macOS or Linux"

    ```bash
    export OPENAI_API_KEY="your-openai-key"
    ```

=== "Windows PowerShell"

    ```powershell
    $env:OPENAI_API_KEY = "your-openai-key"
    ```

## Test a request

To test your API key, ask OpenAI to extract a name and age. To check installation locally, [print the installed version](../../installation.md#check-the-installed-version).

```python
import instructor
from pydantic import BaseModel


class Person(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6-luna")
person = client.create(
    response_model=Person,
    messages=[{"role": "user", "content": "John Doe is 30 years old."}],
)

print(person.name, person.age)
```

To use Claude, install the Anthropic extra, set `ANTHROPIC_API_KEY`, and change the provider string to `anthropic/claude-haiku-5-5`.

Next, [extract your first record](first_extraction.md) or learn how to [define a response model](response_models.md).
