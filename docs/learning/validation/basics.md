---
title: LLM Validation Basics with Instructor
description: Learn how to check required fields, types and bounds on LLM output with Instructor and Pydantic.
---

# LLM Validation Tutorial: Ensure Data Quality with Instructor

Pydantic checks the fields and rules you define. A successful validation guarantees only that the data passed those checks.

## Why LLM Output Validation is Critical

A response can be valid JSON and still omit an age or include a negative price. Put those rules in your response model to catch errors before you use the data.

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐
│ LLM         │ -> │ Instructor   │ -> │ Validated   │
│ Generates   │    │ Validates    │    │ Structured  │
│ Response    │    │ Structure    │    │ Data        │
└─────────────┘    └──────────────┘    └─────────────┘
                          │
                          │ If validation fails
                          ▼
                   ┌─────────────┐
                   │ Retry with  │
                   │ Feedback    │
                   └─────────────┘
```

## Basic LLM Validation Example

See how Instructor validates LLM outputs automatically:

```python
from pydantic import BaseModel, Field
import instructor


# Define validation rules for LLM extraction
class UserProfile(BaseModel):
    name: str
    age: int = Field(ge=13, description="User's age in years")


# Extract and validate LLM output
client = instructor.from_provider("openai/gpt-6-luna")
response = client.create(
    messages=[
        {"role": "user", "content": "My name is Jane Smith and I'm 25 years old."}
    ],
    response_model=UserProfile,  # Automatic validation
)

print(f"User: {response.name}, Age: {response.age}")
```

Key validation features in this LLM tutorial:
- **Constraint Validation**: Age must be ≥ 13 years
- **Automatic Retry**: If the answer fails validation, Instructor can request a correction
- **Type Safety**: Ensures LLM returns proper data types

## Essential LLM Validation Patterns

Common validation rules for LLM outputs:

| Validation | Example | What It Does |
|------------|---------|-------------|
| Type checking | `age: int` | Ensures value is an integer |
| Required fields | `name: str` | Field must be present |
| Optional fields | `middle_name: str \| None = None` | Field can be missing |
| Minimum value | `age: int = Field(ge=18)` | Value must be ≥ 18 |
| Maximum value | `rating: float = Field(le=5.0)` | Value must be ≤ 5.0 |
| String length | `username: str = Field(min_length=3)` | String must be at least 3 chars |

## How LLM Output Validation Works

The LLM validation pipeline in Instructor:

1. **LLM Generation**: Language model produces structured output
2. **Schema Matching**: Instructor maps LLM response to your Pydantic model
3. **Validation Check**: Pydantic validates against defined constraints
4. **Smart Retry**: On failure, errors are sent back to the LLM with context
5. **Success or failure**: The client returns a valid record or raises an exception

## Enhance LLM Validation with Custom Messages

A field description guides the first answer. A validator's error message can guide a correction.

```python
from pydantic import BaseModel, Field, field_validator


class Product(BaseModel):
    name: str
    price: float = Field(description="Price in USD")

    @field_validator("price")
    @classmethod
    def positive_price(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("Use a positive price in USD")
        return value
```

Use `Field(gt=0)` when the built-in message is sufficient.

## Common LLM Validation Use Cases

- **Age Verification**: Ensure extracted ages meet minimum requirements
- **Price Validation**: Verify LLM-extracted prices are positive numbers
- **Email Format**: Validate email addresses from unstructured text
- **Date Constraints**: Ensure dates are within valid ranges
- **Business Rules**: Enforce domain-specific constraints on LLM outputs

## Continue Your LLM Validation Journey

- **[Custom Validators](custom_validators.md)** - Build complex validation logic for LLM outputs
- **[Retry Mechanisms](retry_mechanisms.md)** - Configure how Instructor handles validation failures
- **[Field-Level Validation](field_level_validation.md)** - Validate individual fields in LLM responses
