---
title: Python quickstart
description: Build a Pydantic response model, extract a record with OpenAI, and add field validation, retries, and streaming. Then try the same model with Claude.
---

# Extract and validate your first LLM response {#getting-started-with-instructor}

This guide starts with two fields, a name and an age. You'll add a validation rule, extract a list of addresses, and stream the result as it arrives.

## Installation

Use Python 3.10 or later. This quickstart uses the OpenAI SDK. The base package includes Pydantic and leaves the choice of SDK to you.

```bash
uv add "instructor[openai]"
```

With pip, use `python -m pip install "instructor[openai]"`. See [installation options](installation.md) to choose other SDKs.

## Setting Up Environment

Set `OPENAI_API_KEY` in the environment where you run Python. If you're starting with another provider, [choose its credentials and model](#using-different-providers) first.

## Your First Structured Output

Define the fields you want, then pass the class as `response_model`.

```python
import instructor
from pydantic import BaseModel


class UserInfo(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6-luna")

user_info = client.create(
    response_model=UserInfo,
    messages=[{"role": "user", "content": "John Doe is 30 years old."}],
)

print(f"Name: {user_info.name}, Age: {user_info.age}")
# Output: Name: John Doe, Age: 30
```

`user_info` is an instance of `UserInfo`. Reuse the client for other response types without specifying the provider or model again.

## Validation and Error Handling

Reuse the client above. A field constraint checks the age, and a custom validator requires at least two words in the name for this example.

```python
from pydantic import BaseModel, Field, field_validator


class User(BaseModel):
    name: str
    age: int = Field(gt=0, lt=120)  # Age must be between 0 and 120

    @field_validator('name')
    @classmethod
    def name_must_have_space(cls, v: str) -> str:
        if len(v.split()) < 2:
            raise ValueError('Name must include first and last name')
        return v


user = client.create(
    response_model=User,
    max_retries=2,
    messages=[{"role": "user", "content": "Tom Smith is 25 years old."}],
)
```

If the LLM returns `Tom`, Instructor sends the validator's message, `Name must include first and last name`, back to the LLM. With `max_retries=2`, the LLM gets up to two more attempts to extract `Tom Smith`.

## Working with Complex Models

Use `list[Address]` to validate each address in a person's record.

```python
from pydantic import BaseModel


class Address(BaseModel):
    street: str
    city: str
    state: str
    zip_code: str


class Person(BaseModel):
    name: str
    age: int
    addresses: list[Address]


person = client.create(
    response_model=Person,
    messages=[
        {
            "role": "user",
            "content": """
        Extract: John Smith is 35 years old.
        He has homes at 123 Main St, Springfield, IL 62704 and
        456 Oak Ave, Chicago, IL 60601.
        """,
        }
    ],
)
```

## Streaming Responses

Call `create_partial` with the same `Person` model to see fields appear as the provider sends more data. Early snapshots may have missing fields.

```python
stream = client.create_partial(
    response_model=Person,
    messages=[
        {
            "role": "user",
            "content": "John Smith, 35, lives at 456 Oak Ave, Chicago, IL 60601.",
        }
    ],
)

for partial in stream:
    print(partial)
```

## Using Different Providers

To run the first example with [Claude](integrations/anthropic.md), install `instructor[anthropic]` and set `ANTHROPIC_API_KEY`. Replace only the client line.

```python
client = instructor.from_provider("anthropic/claude-haiku-5-5")
```

For Gemini, choose [Google](integrations/google.md) to call the model directly or [OpenRouter](integrations/openrouter.md) to route the request through the gateway. The [prefix before the first slash](concepts/from_provider.md#provider-string-format) determines which SDK and credentials you need.

## Frequently Asked Questions

### What's the difference between `start-here.md` and `getting-started.md`?

- **[Start Here](./start-here.md)**: Explains what Instructor is and why you'd use it (conceptual overview)
- **Getting Started**: This guide - shows you how to install and use Instructor (practical steps)

### Which provider should I start with?

Start with a [provider you have access to](concepts/from_provider.md#supported-providers). Leave `mode` unset to use its [model defaults](integrations/model-selection.md).

### Do I need to understand Pydantic?

Basic knowledge helps, but you can start with simple models. Providers can limit the schemas they accept. Learn more advanced features as you need them.

### Can I use Instructor with async code?

Use `async_client=True` when creating your client, then `await client.create(...)`. See the [async example](concepts/from_provider.md#async-clients).

### What if validation fails?

Instructor automatically retries with validation feedback. To disable validation retries, pass `max_retries=0` to `create()`. See [retry mechanisms](./learning/validation/retry_mechanisms.md) for details.

[View all FAQs →](./faq.md)

## Next Steps

- Use [typed decisions](./concepts/decisions.md) to classify or score the same input against several questions in one request.
- Learn about [client setup with from_provider](./concepts/from_provider.md) for different LLM providers
- Explore [advanced validation](./concepts/reask_validation.md) to ensure data quality
- Check out the [Cookbook examples](./examples/index.md) for real-world applications
- See how to [use hooks](./concepts/hooks.md) for monitoring and debugging

Already have an SDK client? [Wrap it](concepts/from_provider.md) with a factory such as `instructor.from_openai(sdk, model="gpt-6-luna")`. See the [migration guide](concepts/migration.md) when upgrading from 1.x.

**New to Instructor?** Start with [Start Here](./start-here.md) for a conceptual overview.

For more detailed information on any topic, visit the [Concepts](./concepts/index.md) section.

If you have questions or need help, join our [Discord community](https://discord.gg/bD9YE9JArw) or check the [GitHub repository](https://github.com/567-labs/instructor).
