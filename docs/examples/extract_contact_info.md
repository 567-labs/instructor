---
title: Contact Information Extraction - Lead Generation Automation
description: Extract names and phone numbers with Instructor and check each number against the original message before formatting it.
---

# Customer Information Extraction

## Motivation

A customer types `9172234`. A model could fill in the missing digits and return a valid phone number that belongs to someone else. How can we catch that before saving the lead?

## Defining the Structure

Use two checks in order. A Pydantic `before` validator checks the raw number against the customer's message. Then [`PhoneNumber`](https://docs.pydantic.dev/latest/api/pydantic_extra_types_phone_numbers/) validates the number and formats it as a `tel:` URI.

## Extracting Lead Information

Install the phone number dependencies alongside Instructor.

```shell
pip install instructor "pydantic-extra-types[phonenumbers]"
```

This example expects each international number as a separate word, such as `+14155550123`. Ask for the full number if the customer provides only a fragment. The model can return `null` for a missing or incomplete number.

```python
from collections.abc import Iterable
from typing import Any

import instructor
from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator
from pydantic_extra_types.phone_numbers import PhoneNumber


class Lead(BaseModel):
    name: str
    phone_number: PhoneNumber | None = Field(
        description="Copy the complete international number exactly, or return null."
    )

    @field_validator("phone_number", mode="before")
    @classmethod
    def check_source(cls, value: Any, info: ValidationInfo) -> Any:
        """Check the original text before PhoneNumber formats the value."""
        message = (info.context or {}).get("message", "")
        tokens = {word.rstrip(".,!?") for word in message.split()}
        if value is not None and (not isinstance(value, str) or value not in tokens):
            raise ValueError("Copy a whole number from the message or return null")
        return value


def parse_lead_from_message(message: str) -> Iterable[Lead]:
    """Extract contacts and check their phone numbers against the message."""
    client = instructor.from_provider("openai/gpt-6-luna")
    return client.create(
        response_model=Iterable[Lead],
        messages=[
            {"role": "system", "content": "Extract each named lead and phone number."},
            {"role": "user", "content": "{{ message }}"},
        ],
        context={"message": message},
    )


# Test the checks locally without calling a model.
message = "Call Pat at +14155550123."
lead = Lead.model_validate(
    {"name": "Pat", "phone_number": "+14155550123"},
    context={"message": message},
)
print(lead.phone_number)
# Output: tel:+1-415-555-0123

try:
    Lead.model_validate(
        {"name": "Pat", "phone_number": "+14155550123"},
        context={"message": "Call Pat at 9172234"},
    )
except ValidationError as exc:
    print(exc.errors()[0]["msg"])
    # Output: Value error, Copy a whole number from the message or return null
```

## Evaluating Lead Extraction

To try the model, set `OPENAI_API_KEY` and call `parse_lead_from_message(message)`. [`Iterable[Lead]`](../concepts/lists.md) lets the model return multiple leads. Instructor uses the same [context](../concepts/templating.md) to render the prompt and validate the response. If the model invents digits, Instructor can [retry the extraction](../concepts/retrying.md).

This check splits on whitespace and strips common trailing punctuation. Adapt it for numbers that contain spaces. When a message names several people, check which number belongs to each person before updating a contact.
