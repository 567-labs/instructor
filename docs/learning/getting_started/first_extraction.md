---
title: Your First LLM Extraction with Instructor
description: Step-by-step tutorial for your first structured data extraction from language models using Instructor and Pydantic.
---

# Your First LLM Extraction: Structured Outputs Tutorial

[Install `instructor[openai]`](installation.md) and set `OPENAI_API_KEY` to run this example.

## Quick Start: Extract Structured Data from LLMs

Define the name and age as fields on a Pydantic model. Instructor asks the model for those fields and validates the answer.

```python
from pydantic import BaseModel
import instructor


# 1. Define your data model for LLM extraction
class Person(BaseModel):
    name: str
    age: int


# 2. Initialize Instructor with your LLM provider
client = instructor.from_provider("openai/gpt-6-luna")

# 3. Extract structured data from LLM
person = client.create(
    response_model=Person,  # Type-safe extraction
    messages=[{"role": "user", "content": "John Doe is 30 years old"}],
)

# 4. Use validated, structured data from LLM
print(f"Name: {person.name}, Age: {person.age}")
# Output: Name: John Doe, Age: 30
```

## How Instructor LLM Extraction Works

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐
│ Define      │ -> │ Instruct LLM │ -> │ Get Typed   │
│ Structure   │    │ to Extract   │    │ Response    │
└─────────────┘    └──────────────┘    └─────────────┘
```

Understanding the LLM structured output pipeline:

### Step 1: Define Your LLM Output Schema

```python
class Person(BaseModel):
    name: str
    age: int
```

Pydantic models define the structure for LLM outputs:
- `name`: String field for extracting names from LLM
- `age`: Integer field with automatic type validation

### Step 2: Configure Your LLM Client

In `openai/gpt-6-luna`, the prefix selects the OpenAI SDK and credentials. The model ID becomes the default for requests on this client. See [provider matching](../../concepts/from_provider.md#provider-string-format) for IDs containing more than one slash.

### Step 3: Execute LLM Extraction

The quickstart passes `Person` as `response_model` and the input text in `messages`. You can reuse the client with different text and different response types.

### Step 4: Work with Validated LLM Data

```python
print(f"Name: {person.name}, Age: {person.age}")
```

On success, `person` is a validated instance. See [retry mechanisms](../validation/retry_mechanisms.md) for how to handle an answer that fails validation.

## Enhance LLM Extraction with Field Descriptions

Improve LLM accuracy by providing clear field descriptions:

```python
from pydantic import BaseModel, Field


class Person(BaseModel):
    name: str = Field(description="Person's full name")
    age: int = Field(description="Person's age in years")
```

Field descriptions act as prompts, guiding the LLM to extract exactly what you need.

## Handle Optional Data in LLM Responses

Real-world LLM extractions often have missing data. Handle it gracefully:

```python
class Person(BaseModel):
    name: str
    age: int | None = None  # Now age is optional
```

## Continue Your LLM Tutorial Journey

You've successfully extracted structured data from an LLM! Next steps:

1. **[Advanced Response Models](response_models.md)** - Complex schemas for LLM outputs
2. **[Multi-Provider Setup](../../concepts/from_provider.md)** - Choose a provider and check its defaults
3. **[Production Patterns](../patterns/simple_object.md)** - Real-world LLM extraction examples

## Common LLM Extraction Patterns

- **Entity Extraction**: Names, dates, locations from unstructured text
- **Sentiment Analysis**: Structured sentiment scores with reasoning
- **Data Classification**: Categorize text into predefined schemas
- **Information Parsing**: Convert documents into structured databases

Ready to build more complex LLM extractions? Continue to [Response Models](response_models.md) →
