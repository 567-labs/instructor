---
title: Semantic validation with LLMs
description: Check the meaning of a field with llm_validator, control suggested changes and account for the extra model request.
---

# Semantic Validation with LLMs

Use `llm_validator` for judgments such as whether a support ticket
describes a problem clearly. Use Python or Pydantic for exact
requirements such as length, format and membership in a set. A model
can make mistakes and cannot independently verify facts it hasn't seen.

## Basic Usage

Install `instructor[openai]` and set `OPENAI_API_KEY`. The client can
also be a synchronous Instructor client for another provider.

```python
from typing import Annotated

import instructor
from pydantic import AfterValidator, BaseModel, Field

client = instructor.from_provider("openai/gpt-6-luna")
check_summary = instructor.llm_validator(
    "The summary identifies the affected feature and describes the observed problem.",
    client=client,
)


class Ticket(BaseModel):
    summary: Annotated[
        str, Field(min_length=8, max_length=240), AfterValidator(check_summary)
    ]


ticket = Ticket(summary="The calendar view shows Tuesday's meetings on Monday.")
print(ticket.summary)
```

## Validation Flow

1. Pydantic checks the field type and length before the model call.
2. Instructor sends the rule and candidate as JSON in a user message.
   A separate system message asks the model to treat both as data.
3. A positive judgment returns the original string. A negative judgment
   raises a validation error. If Instructor is extracting a `Ticket`,
   the outer request can [retry with feedback](reask_validation.md).

The example validates a ticket directly. A rejected ticket raises
Pydantic's `ValidationError`. No outer extraction or retry takes place.

## Advanced Configuration

| Option | Effect |
| --- | --- |
| `client` | Selects the provider and supplies the default model and sampling options. |
| `model` | Overrides the bound model for this check. Required on an unbound client outside OpenAI. |
| `temperature` | Overrides the client's sampling setting when the selected model accepts it. |
| `allow_override` | Defaults to `False`. If enabled, a rejected value is replaced when the model supplies a correction. |

An override can change a user's words. The correction does not pass
through this validator a second time. Recheck any exact constraints
that must hold after an override. Keep the default for quotations,
identifiers and other values that must match the source.

## Working with Evidence

For cross-field rules, use a [model validator](validation.md) with
[source context](reask_validation.md). For example, require a supporting
quote for a positive relevance judgment and check in Python that the
quote occurs in the source. See [exact citations](../examples/exact_citations.md).

## Performance Considerations

Each invocation can make an additional provider request, including
during a validation retry. Keep cheap checks first. The nested client
has its own retries and [usage accounting](usage.md). An outer token
budget cannot limit independent requests made inside a validator.
Use a synchronous client and consider the latency before attaching this
validator to every item in a large collection.
