---
title: How Instructor works
description: Define a Pydantic model and use Instructor to extract a name, age, and city from a sentence.
---

# How Instructor turns LLM responses into Python objects {#start-here-instructor-for-beginners}

## What is Instructor?

Suppose you need a name, age, and city from a sentence. Define those fields in a Pydantic model called `Person`. Instructor asks the LLM for the three fields and returns a `Person` instance.

### Where Instructor Fits

Here's how Instructor fits into your application:

```mermaid
flowchart LR
    A[Your Application] --> B[Instructor]
    B --> C[LLM Provider]
    C --> B
    B --> A

    style B fill:#e2f0fb,stroke:#b8daff,color:#004085
```

If the LLM leaves out `city`, Pydantic reports the missing field. Instructor can send that error to the LLM and ask it to try again.

## A Simple Example

[Install `instructor[openai]`](./installation.md) and set `OPENAI_API_KEY` before running this example.

```python
import instructor
from pydantic import BaseModel


# Define the structure you want
class Person(BaseModel):
    name: str
    age: int
    city: str


# Connect to the LLM with Instructor
client = instructor.from_provider("openai/gpt-6-luna")

# Extract structured data
person = client.create(
    response_model=Person,
    messages=[
        {
            "role": "user",
            "content": "Extract: John is 30 years old and lives in New York.",
        }
    ],
)

# Now you have a structured object
print(f"Name: {person.name}")  # Name: John
print(f"Age: {person.age}")  # Age: 30
print(f"City: {person.city}")  # City: New York
```

[Add field validation to your response model](./getting-started.md).

## Key Concepts

Here are the main concepts you need to know:

### 1. Response Models

Response models define the structure you want the LLM to return. They are built using Pydantic, which is a data validation library.

```python
from pydantic import BaseModel, Field


class User(BaseModel):
    name: str = Field(description="The user's full name")
    age: int = Field(description="The user's age in years")
    # The descriptions help the LLM understand what to extract
```

### 2. Client Setup

`from_provider` matches the prefix before the first slash. Everything after it is the model ID. For example, `openrouter/google/gemini-3.8-flash` sends `google/gemini-3.8-flash` to [OpenRouter](integrations/openrouter.md). Calling `google/gemini-3.8-flash` connects to [Google](integrations/google.md) directly.

Choose one provider and configure its SDK and credentials. To try the example with [Claude](integrations/anthropic.md), change `openai/gpt-6-luna` to `anthropic/claude-haiku-5-5`. The model class and `create` call stay the same.

### 3. Modes

Modes control how Instructor gets structured data from the LLM. Leave `mode` unset for the [provider and model default](concepts/from_provider.md#default-modes). You can [choose a supported mode](./modes-comparison.md) or use [typed decisions](./concepts/decisions.md) for classification and scoring.

[Learn more about client setup →](./concepts/from_provider.md)

## Common Use Cases

Here are some popular ways people use Instructor:

1. **Data extraction**: Pull structured information from text documents
2. **Form filling**: Convert free-text into form fields
3. **Classification**: Sort content into predefined categories
4. **Content generation**: Create structured content like articles or product descriptions
5. **API integration**: Format LLM outputs to match API requirements

## Next Steps

Now that you understand the basics, here are some suggested next steps:

1. **Try the [Getting Started Guide](getting-started.md)** for a more in-depth tutorial
2. **Explore the [Cookbook Examples](examples/index.md)** for practical use cases
3. **Learn about [Validation](concepts/validation.md)** to ensure data quality
4. **Check out [Streaming](concepts/partial.md)** for handling large responses
5. **Understand [Providers](integrations/index.md)** to use different LLM services

## Common Questions

### Do I need to understand Pydantic?

While knowing Pydantic helps, you don't need to be an expert. The basic patterns shown above will get you started. You can learn more advanced features as you need them.

### Which LLM provider should I use?

Start with a [provider](integrations/index.md) and model your account can access. The [install guide](installation.md) lists the SDKs you need.

### Is Instructor hard to learn?

No! If you're familiar with Python classes and working with APIs, you'll find Instructor straightforward. The core concepts are simple, and you can gradually explore advanced features.

### How does Instructor compare to other libraries?

Instructor focuses on typed outputs. It uses the provider SDK to send your request and Pydantic to validate the result. You can wrap an existing SDK client to keep its configuration.

## Getting Help

If you get stuck:

- Check the [FAQ](faq.md) for common questions
- Browse the [Examples](examples/index.md) for similar use cases
- Join our [Discord community](https://discord.gg/bD9YE9JArw) for real-time help
- Look for related topics in the [Concepts](concepts/index.md) section

Welcome aboard, and happy extracting!
